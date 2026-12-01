# Caster Copilot

Grounded, cited RAG assistant that answers live-broadcast questions about the Dota 2 pro scene.

Core principle: **a wrong stat on air is worse than no answer.** Every fact in an answer carries a
citation, numbers come straight from a stats database, and when the system can't ground an answer
it refuses instead of guessing.

- Full system design: `docs/design.md`
- Plain-language explainer: `docs/PROJECT_FUNDAMENTALS.md`
- Presentation guide (mobile-friendly): `docs/presentation-guide.html`

## How it works

```
query → router ─┬─ stats/mixed ──────► stats_path (SQLite)            ─┐
                └─ text/patch/mixed ─► hybrid (Qdrant dense + BM25)   ─┤
                                                                       ▼
                         score gate (top < 0.35 or empty → refuse)
                                                                       ▼
                    generate (Gemini, cite every sentence) → strip uncited
                                                                       ▼
                         {answer, citations, route, grounded}
```

1. **Route**: regex rules sort the question into `stats`, `text`, `patch` or `mixed`. Gemini classifies
   only when no rule matches.
2. **Retrieve**: stats come from SQLite stat cards (OpenDota). Text comes from hybrid search over
   Liquipedia chunks (60% dense bge-small vectors, 40% BM25). Questions that name a team, player or
   tournament rank that page's passages first.
3. **Gate**: if the best retrieval score is below 0.35, the system refuses before the LLM runs.
4. **Generate**: Gemini answers only from the retrieved context and cites every sentence with `[n]`.
5. **Strip**: any sentence without a citation is removed. Answers that only say "the context doesn't
   cover this" become refusals.

### Safety layers

| Layer | What it stops |
|-------|---------------|
| Score gate | Answering from weak or empty retrieval |
| Strict prompt + `NOT_GROUNDED` | The model inventing facts not in the context |
| Uncited-sentence stripping | Unsupported claims slipping into an answer |
| Non-answer filter | Evasive "context doesn't cover…" answers shown as real ones |

Stats are never embedded in the vector store. Hero win rates always state the sample size, and
samples under 20 games are flagged as small.

### Gemini fallback chain

Primary model (`gemini-flash-latest`) → backup model (`gemini-flash-lite-latest`) → source passages
quoted verbatim. Each model call has a timeout and retries on 429/5xx. The website (`POST /api/ask`)
always returns something; the original `POST /ask` returns 503 + `Retry-After` when every model is down.

## Final data set

Rebuilt 2026-11-30 (previous data kept in `data/backup-2026-11-30/`):

| Source | Contents |
|--------|----------|
| OpenDota → SQLite | Heroes, per-patch hero win/pick/ban stats, 10 teams (IDs verified), recent matches |
| Liquipedia → Qdrant + BM25 | 9 team pages, 14 players, 6 tournaments (TI 2024–2026, EWC 2025, …), patches 7.40 / 7.41 / 7.41f / 7.42 / 7.42a |
| Total | **1,220 chunks**, every Liquipedia chunk carries its page URL (CC-BY-SA attribution) |

OpenDota (60 req/min) and Liquipedia (1 req/2s, `action=parse` 1 req/30s) rate limits are respected
and responses are cached under `data/cache/`.

## Final results

| Check | Result |
|-------|--------|
| Fast test suite (`pytest`) | **131 passed**, 2 deselected, no network |
| Model test suite (`pytest -m model`) | **2 passed** |
| Live questions (stats, teams, players, patches, tournaments) | **14 / 16 grounded** with citations |
| Out-of-scope questions ("capital of France", "TI 2030") | **Refused**, as intended |
| Gemini outage | Website still answers via backup model or quoted sources |

The original 61 tests from the first build still pass unchanged; 70 tests were added for the fallback
chain, coverage improvements and bug fixes.

## Website

With the server running, open <http://localhost:8000/>. TEC-branded page (bg `#121212`, primary
`#6654FF`, Inter) built with plain HTML/CSS/JS, no build step:

- Example question chips, recent questions, `/` to focus the input, `?q=` deep links
- Route, grounded and engine badges on each answer
- Clickable `[n]` citations that jump to source cards with links
- Copy answer with sources
- Loading, error and refusal states; bullet lists and bold rendered

Swagger UI: <http://localhost:8000/docs>. Health check: `GET /health`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Create `.env` in the project root:

```
GEMINI_API_KEY=your-key
GEMINI_FLASH_MODEL=gemini-flash-latest
LIQUIPEDIA_USER_AGENT=CasterCopilot/0.1 (your contact info)
```

Optional: `GEMINI_FALLBACK_MODEL` (default `gemini-flash-lite-latest`), `GEMINI_TIMEOUT_SECONDS` (15),
`GEMINI_MAX_RETRIES` (1), `EMBED_MODEL_NAME` (`BAAI/bge-small-en-v1.5`), `REFUSAL_SCORE_THRESHOLD` (0.35).

## Run

```powershell
# tests
.venv\Scripts\python.exe -m pytest              # fast suite, no network
.venv\Scripts\python.exe -m pytest -m model     # embedding model tests (downloads ~130MB once)

# ingest (stop the server first)
.venv\Scripts\python.exe scripts\ingest_all.py

# serve
.venv\Scripts\python.exe scripts\serve.py       # or: -m uvicorn caster_copilot.main:app --reload
```

Ask from PowerShell:

```powershell
$body = @{ query = "What is Invoker's win rate?" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/api/ask -Method Post -ContentType "application/json" -Body $body
```

Edit `DEFAULT_TARGETS` in `scripts/ingest_all.py` to add teams, players, tournaments or patches, then
re-run ingest and restart the server (data loads once at startup).

**Note:** embedded Qdrant locks `data/qdrant_local/` to one process. Stop the server before running
ingest or the eval harness.

## Deliberate scope choices

- No reranker: hybrid fusion plus the named-page boost covers exact-name misses at this corpus size.
  A slot is left between retrieval and generation for one.
- Qdrant runs embedded instead of in Docker. Same client API as a production Qdrant server.
- Chunks are sized in words (~500), not tokens.
- No auth, Kubernetes or production hardening.

## Known limitations

- **Tournament winners** ("Who won TI 2025?") refuse: Liquipedia renders final standings in a
  dynamic bracket that isn't in the page HTML. Fix: pull league results from OpenDota.
- **Per-player stats** are not ingested; player questions answer from Liquipedia text only.
- **Team Vision** has no Liquipedia page.
- **Eval gold set**: `eval/run_eval.py` (precision/recall@5, MRR, routing accuracy, hallucination
  rate, refusal correctness) is built and unit-tested, but `eval/gold_set.json` hasn't been written,
  so the harness hasn't run against live data. Targets: recall@5 ≥ 0.8, MRR ≥ 0.7, routing ≥ 10/12,
  zero invented numbers, 100% refusal on ungroundable questions.

## Conclusion

Caster Copilot is complete as a working slice. It ingests real OpenDota and Liquipedia data, routes
each question to the right store, answers with a citation on every sentence, and refuses when it
can't ground an answer. It keeps working through Gemini outages and runs behind a branded website.
131 tests pass and 14 of 16 live questions return grounded answers; the two misses are tournament
winners, a known data-source gap. Next steps, in order: write the eval gold set and run the harness,
add tournament results from OpenDota, then ingest per-player stats.
