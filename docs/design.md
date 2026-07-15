# Caster Copilot — System Design (Part A)

A grounded, cited retrieval assistant that answers live-broadcast questions about the
Dota 2 pro scene by routing across three shapes of public data: structured stats,
editorial text, and versioned patch notes.

- **Title:** Dota 2 (recommended; all sources public)
- **Stack:** Python · Gemini API (answer gen) · Qdrant (vectors) · local bge/e5
  embeddings · SQLite (stats) · FastAPI (serving)
- **Effort cap:** ~8–10 focused hours on the working slice.

> Design principle from the brief: judgment and honest measurement over feature
> count. A wrong stat read on air is worse than no answer — so refusal is a
> first-class path, not an error case.

---

## 1. Architecture

```
                      ┌─────────────── INGEST (offline, cached, rate-limited) ──────────────┐
OpenDota API   ──────▶ stats fetcher ──▶ SQLite (matches, heroes, teams, players) + stat cards
Liquipedia API ──────▶ text fetcher  ──▶ chunker ──▶ local embed (bge) ──▶ Qdrant (editorial)
Patch notes    ──────▶ patch fetcher ──▶ chunker ──▶ local embed (bge) ──▶ Qdrant (patch, versioned)
                      └──────────────────────────────────────────────────────────────────────┘

  query
    │
    ▼
 ┌────────┐   route     ┌───────────────────────────── parallel ─────────────────────────────┐
 │ ROUTER │────────────▶│  stats_path (SQLite)   │  hybrid_retrieve (Qdrant dense + BM25)     │
 └────────┘             └───────────────────────────────────────────────────────────────────┘
    │  (stats│text│patch│mixed)                              │
    │                                                        ▼
    │                                              ┌───────────────────┐
    └─────────────────────────────────────────────▶│ GROUND + CITE     │──▶ {answer, citations,
                                                    │ (Gemini, strict)  │      route, grounded}
                                                    └───────────────────┘
                                                             │
                                                             └▶ REFUSE if empty / low-confidence
```

## 2. Components

Each unit has one purpose, a defined interface, and is independently testable.

| Unit | Purpose | Depends on |
|------|---------|-----------|
| `ingest/opendota.py` | Pull stats JSON, respect 60/min | HTTP, cache |
| `ingest/liquipedia.py` | Pull editorial via MediaWiki API, 1 req/2s, UA header | HTTP, cache |
| `ingest/patches.py` | Pull versioned patch notes | HTTP, cache |
| `index/stats_db.py` | Load stats into SQLite + precompute stat cards | SQLite |
| `index/chunk.py` | Section-aware chunking of text/patch | — |
| `index/embed.py` | Local bge/e5 embeddings | sentence-transformers |
| `index/qdrant_store.py` | Upsert/query vectors with metadata filters | Qdrant |
| `router.py` | Classify query → path(s) | rules + Gemini Flash |
| `retrieve/stats_path.py` | Answer numeric asks from SQLite / cards | stats_db |
| `retrieve/hybrid.py` | Dense (Qdrant) + BM25 merge for text/patch | qdrant_store |
| `generate.py` | Grounded, cited answer or refusal | Gemini |
| `api.py` | `POST /ask` FastAPI endpoint | all above |
| `eval/run_eval.py` | Retrieval + groundedness metrics on gold set | all above |

## 3. Key design decisions

### 3.1 Structured stats: precompute cards + request-time query (hybrid)
The core "structured vs text" problem. **Decision:** precompute *stat cards*
(hero win rate this patch, team last-10, player-on-hero recent GPM) as denormalized
rows for the common question shapes, AND keep the raw stats in SQLite so the
stats path can run a live query for the long tail. Cards give sub-100ms hits for
hot questions; SQLite covers the rest without shipping every possible card.
Stats are **never** embedded into the vector store — numbers must come from the
structured source verbatim, so they can never be paraphrased or hallucinated.

### 3.2 Chunking
Editorial/patch text is chunked **section-aware** (~300–500 tokens, split on
MediaWiki/patch headings, never mid-sentence), each chunk tagged with metadata:
`source`, `entity` (team/player/hero), `patch_version`, `url`. Patch chunks carry
their version so "latest patch" filters correctly.

### 3.3 Routing (hybrid rules + LLM)
Fast lexical signals (`win rate`, `last N`, `roster`, `patch`, hero/team names)
resolve obvious queries at ~0ms. Ambiguous or mixed queries fall back to a single
Gemini-Flash classifier call returning a structured intent. Router output drives
which path(s) run, in parallel when mixed.

### 3.4 Hybrid retrieval
Text/patch path = dense (Qdrant, bge embeddings) + BM25 lexical, score-merged.
Lexical rescues exact hero/team/player names that dense retrieval blurs. Metadata
filters (e.g. `patch_version = latest`) applied pre-retrieval. BM25 runs in-process
(`rank_bm25` over the chunk corpus) — at slice scale (hundreds of chunks) this is
simpler and faster than Qdrant sparse vectors; at production scale it would move
into Qdrant as sparse vectors so both signals are served from one store.

**Reranking — deliberately deferred.** At slice scale the corpus is small, hybrid
merge already recovers exact-name misses, and a cross-encoder pass would spend
100–300ms of a tight live budget for little precision gain. A reranker earns its
place when the corpus grows past ~10k chunks or when mixed-query precision@k
measurably drops in eval — the interface leaves a slot for it between retrieval
and generation.

### 3.5 Grounding & hallucination control
Generation prompt is strict: answer **only** from the retrieved context block;
every factual claim cites a source id; numbers are copied from stat rows, not
generated. Liquipedia-sourced citations carry explicit CC-BY-SA 3.0 attribution
(source name + page URL), per their license terms.

**Refusal signal (concrete, not vibes).** Raw dense-similarity scores are poorly
calibrated, so refusal is triggered by two checks: (1) *pre-generation* — refuse
if the top hybrid-merged score falls below a threshold τ tuned on the gold set's
should-refuse questions; (2) *post-generation* — a cheap validator scans the
answer and refuses/strips any sentence carrying a factual claim with no citation
id. Empty retrieval short-circuits straight to refusal ("I can't ground that
right now").

## 4. Freshness
- **Stats:** short TTL, incremental refresh — only re-pull matches/rosters newer
  than the last sync (OpenDota match ids are monotonic). During a live event a
  refresh loop re-pulls the active teams' recent matches on a short cadence.
  Honest floor: OpenDota's pro-match parsing lags minutes behind game end, so
  "real-time" is not achievable from this source — the system reports the data's
  as-of time rather than pretending otherwise.
- **Text:** long TTL; re-fetch only on cache miss or explicit patch bump.
- **Patch:** versioned; a new patch page is a new set of chunks, old ones retained
  for historical questions but filtered out of "latest" queries.
- Stale numbers are a live failure, so the stats path always reports the data's
  as-of timestamp in the citation.

## 5. Latency budget (target: a few seconds)
| Stage | Budget | Lever |
|-------|--------|-------|
| Router | ~200ms | rules first, Flash only on ambiguity |
| Query embedding | ~30–50ms | local bge, model kept warm in memory |
| Retrieval | ~500ms | parallel stats+text, cached embeddings, warm Qdrant |
| Generation | ~1–2s | Gemini **Flash** (small, fast), tight context |
| **Total (worst case)** | **~2.3–2.8s** | within the "few seconds" live target |
| Cache hits | ~0ms | stat cards, embedding cache |

## 6. Evaluation
- **Gold set:** 12 QA pairs spanning the 4 question types (stat / knowledge /
  patch / mixed), each labeled with expected route, expected sources, and
  expected answer facts — plus 2–3 deliberately ungroundable questions to test
  refusal. Answers are derived from the ingested subset so every expected fact
  is verifiable against the actual corpus.
- **Retrieval metrics:** precision/recall@k, MRR on the text path.
- **Routing accuracy:** predicted route vs. expected route label — the router is
  a scored component, so it gets its own metric.
- **Answer metrics:** groundedness (every claim traces to a retrieved source),
  correctness (stat matches source), **hallucination rate** (claims with no
  supporting source ÷ total claims), refusal-correctness (does it refuse when it
  should). Reported honestly from `eval/run_eval.py`, not asserted.
- **What "good" looks like:** recall@5 ≥ 0.8 and MRR ≥ 0.7 on the text path,
  routing accuracy ≥ 10/12, zero invented numbers, hallucination rate ~0, and
  100% refusal on the ungroundable set. Misses get reported with the failing
  case, not hidden.

## 7. Failure modes & guardrails
| Situation | Behavior |
|-----------|----------|
| Empty / low-confidence retrieval | Refuse; no guess |
| Conflicting sources | Surface both with citations, flag the conflict |
| Out-of-scope question | Say it's out of scope |
| Source rate-limited / down | Serve cache; report staleness in citation |
| Stat card miss | Fall back to live SQLite query |

## 8. Scaling & cost (on their stack)
Maps cleanly to Basik's stack: **Qdrant** already chosen; **MongoDB** would replace
SQLite for app data at scale; **vLLM** would replace the Gemini call with a
self-hosted model behind the same `generate.py` interface. The FastAPI slice
exposes the same JSON contract a **NestJS** service would consume — it can sit
behind the NestJS backend as an internal service, or the thin orchestration
layer ports to TypeScript directly. Bottlenecks: embedding
throughput at ingest (batchable, offline) and generation latency (mitigated by
Flash-class / small self-hosted models and aggressive caching). Cost sits in
generation calls — routing keeps them minimal and cache keeps them rare.

## 9. Scope for the working slice
**In:** real subset ingest (a set of heroes, a few teams + recent matches, a
couple of player/tournament pages, 1–2 patch pages), stats path, hybrid text
retrieval, router, grounded cited generation, eval harness, `/ask` API.
**Stretch (only if time):** reranker, response caching, streaming.
**Out:** auth, UI, k8s, large-scale ingestion, prod hardening.
