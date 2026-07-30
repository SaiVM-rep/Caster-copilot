# Caster Copilot — Core Fundamentals (Presentation Notes)

## 1. What is this project, in one sentence?

A question-answering assistant for Dota 2 esports casters that answers
live-broadcast questions ("What's Invoker's win rate this patch?") using only
real, sourced data — and refuses to answer rather than make something up.

## 2. The problem it solves

Live casters need fast facts during a broadcast (stats, rosters, patch
changes) but can't trust a generic chatbot to be accurate — a wrong stat said
on air is embarrassing and hard to walk back. This project is "grounded RAG":
every factual sentence the system produces must be backed by a citation to a
real source. If it can't find a real source, it says so instead of guessing.

## 3. The big idea: Retrieval-Augmented Generation (RAG)

Instead of asking an LLM to answer from memory (which can hallucinate), the
system:
1. Looks up real data relevant to the question first ("retrieval").
2. Hands that data to the LLM as context and says "only use this" ("augmented
   generation").
3. Strips out any sentence the LLM produces that isn't tagged with a citation.

This is the same pattern used in most production AI search/answer tools —
the value here is doing it specifically for fast-moving esports data with two
very different kinds of "truth": structured stats and prose/editorial text.

## 4. The two kinds of data, and why there are two databases

Esports questions fall into two shapes, so the project uses two storage
engines, each suited to its shape:

| Data shape | Example question | Storage | File |
|---|---|---|---|
| Structured numbers | "What's Invoker's win rate?" "Team X's last 10 results?" | SQLite (`data/caster_copilot.sqlite`) | `index/stats_db.py` |
| Unstructured knowledge | "Who is on Team X's roster?" "What changed in the latest patch?" | Vector DB — Qdrant (`data/qdrant_local/`) | `index/qdrant_store.py` |

- **SQLite** holds exact, queryable facts pulled from the OpenDota API: hero
  win rates per patch, team match history, player GPM (gold-per-minute) per
  hero. Simple tables, simple SQL lookups — no ambiguity, no guessing.
- **Qdrant** (a vector database) holds chunks of prose scraped from
  Liquipedia (team pages, patch notes, hero history) converted into
  embeddings — numeric fingerprints of meaning. This lets the system find
  relevant paragraphs by *meaning*, not just exact keyword match, e.g. "who
  joined the roster recently" can match a paragraph that never uses the word
  "recently."

Both run embedded (in-process) — no separate database server to stand up,
which keeps the whole thing runnable on a laptop.

## 5. How a question actually flows through the system

```
User question
     │
     ▼
[Router]  ──── decides: is this a "stats" question, a "text" question,
     │          a "patch" question, or "mixed"?
     │
     ├── stats/mixed ──► SQLite lookup (exact facts + citation)
     │
     ├── text/patch/mixed ──► Hybrid search over Qdrant + BM25
     │                         (semantic + keyword search combined)
     │
     ▼
[Score gate] ── if nothing found, or best match too weak → refuse
     │
     ▼
[LLM generation] ── LLM must cite every factual sentence as [1], [2]...
     │
     ▼
[Citation filter] ── any sentence without a citation gets deleted
     │
     ▼
Final answer + citations + which route was used
```

Each stage lives in its own file:

- **Router** (`router.py`) — first tries fast keyword rules (regex for
  words like "win rate," "roster," "nerfed"); only calls the LLM to classify
  the question if the rules can't decide. This keeps most requests cheap and
  fast, and only spends an LLM call on ambiguous cases.
- **Stats path** (`retrieve/stats_path.py`) — pulls the exact stat card from
  SQLite for whatever entities (hero/team/player) were mentioned.
- **Hybrid search** (`retrieve/hybrid.py`) — runs two searches in parallel and
  fuses them:
  - **Dense/vector search** (Qdrant) — finds text that means the same thing.
  - **BM25** — classic keyword search, good at exact names/terms dense search
    can miss.
  - Scores from both are normalized and blended (60% dense / 40% lexical by
    default) so neither method dominates.
- **Pipeline** (`pipeline.py`) — the orchestrator that wires router → retrieval
  → score threshold → generation together into one `ask()` call.
- **Generation** (`generate.py`) — sends the retrieved facts to Gemini with a
  strict system prompt ("cite every claim or say NOT_GROUNDED"), then
  double-checks the output itself: any sentence missing a citation tag is
  deleted before the answer goes out. This is a safety net in case the LLM
  doesn't perfectly follow instructions.

## 6. Why the "refusal" behavior matters

If nothing relevant is retrieved, or the best match's confidence score is
below a threshold (0.35 by default), the system returns a canned refusal
instead of forcing the LLM to answer. This is the core trust mechanism: an
assistant that says "I can't ground that right now" is safer on a live
broadcast than one that guesses confidently and is wrong.

## 7. How data gets in (ingestion)

`scripts/ingest_all.py` is the one script that populates both databases:

- Pulls hero/team/match/player stats from the **OpenDota API** → writes to
  SQLite.
- Pulls team/patch/hero pages from **Liquipedia** → chunks the text
  (`index/chunk.py` splits by section, then by ~500-word windows) → embeds
  each chunk (`index/embed.py`, using a local embedding model, `bge-small`)
  → writes vectors to Qdrant.
- Also writes a flat `data/chunks.jsonl` backup so the BM25 keyword index can
  be rebuilt at server startup without re-calling the network.
- Respects each API's rate limits and caches raw responses so re-runs don't
  re-hit the network.

## 8. How it's served

`api.py` exposes a small FastAPI app with two endpoints:
- `GET /health` — liveness check.
- `POST /ask` — takes `{"query": "..."}`, runs the full pipeline, returns the
  answer, citations, which route was taken, and whether it was grounded.

`wiring.py` is the "assembly" file: at real startup it builds the actual
SQLite connection, Qdrant client, BM25 index (rebuilt from `chunks.jsonl`),
embedder, and Gemini client, then hands them to the pipeline as one bundle
(`PipelineDeps`). Every other module only depends on abstract interfaces
(Python `Protocol`s), so tests can swap in fakes without touching real
databases or the network — this is why the test suite runs in ~2 seconds.

## 9. How correctness is measured

`eval/run_eval.py` scores the system against a gold-standard set of Q&A pairs
(`eval/gold_set.json`) on:
- **Precision/Recall@k, MRR** — did retrieval find the right chunks?
- **Routing accuracy** — did the router pick the right path?
- **Hallucination rate** — citation-aware check that every factual sentence
  is actually backed by a source.
- **Refusal accuracy** — does it correctly refuse when it should?

## 10. One-slide summary

> Caster Copilot answers Dota 2 broadcast questions by routing each question
> to the right data source (exact stats in SQLite, or semantic + keyword
> search over Liquipedia text in Qdrant + BM25), forces the LLM to cite every
> claim, deletes anything uncited, and refuses outright rather than guess —
> all running locally with embedded databases, no server infrastructure
> required.
