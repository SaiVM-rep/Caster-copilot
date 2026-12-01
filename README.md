# Caster Copilot

Grounded, cited RAG assistant for live Dota 2 broadcast questions. See
`docs/design.md` for the full system design (Part A) and
`docs/superpowers/plans/2026-07-15-caster-copilot-slice.md` for the build plan.

## Setup

    python -m venv .venv
    .venv/Scripts/python.exe -m pip install --upgrade pip
    .venv/Scripts/python.exe -m pip install -e ".[dev]"
    cp .env.example .env   # then fill in GEMINI_API_KEY

## Run the tests

    .venv/Scripts/python.exe -m pytest                 # fast suite, no network
    .venv/Scripts/python.exe -m pytest -m model         # + embedding model tests (downloads ~130MB once)

## Ingest a real data subset

    .venv/Scripts/python.exe scripts/ingest_all.py

Populates `data/caster_copilot.sqlite`, `data/qdrant_local/` (embedded Qdrant,
no server needed), and `data/chunks.jsonl`. Respects OpenDota (60/min) and
Liquipedia (1 req/2s) rate limits and caches responses under `data/cache/`.

`scripts/ingest_all.py`'s `DEFAULT_TARGETS` is filled in with a live subset
(Team Falcons, Tundra, Gaimin Gladiators, Team Liquid, BetBoom, Team Vision +
a handful of players/tournaments/patches) — edit it directly to add or swap
targets, then re-run; `QdrantStore` upserts so re-running is safe and additive.

Note: embedded Qdrant locks `data/qdrant_local/` to a single process. Stop
the `uvicorn` server (below) before running ingest or the eval harness, or
you'll hit `RuntimeError: Storage folder ... already accessed by another
instance of Qdrant client`.

## Run the API

    .venv/Scripts/python.exe -m uvicorn caster_copilot.main:app --reload

or, using the bundled launcher (same defaults, plus `--host`/`--port`/`--no-reload`):

    .venv/Scripts/python.exe scripts/serve.py

    curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
      -d '{"query": "What is Invoker'\''s win rate in the current patch?"}'

## Website

With the API running, open <http://localhost:8000/> — a TEC-branded page to ask questions and read
cited answers. It calls `POST /api/ask`, which always returns an answer: primary Gemini model →
backup model (`GEMINI_FALLBACK_MODEL`, default `gemini-flash-lite-latest`) → source passages quoted
verbatim. The original `POST /ask` contract is unchanged (returns 503 if every model is down).

## Run the eval harness

    .venv/Scripts/python.exe eval/run_eval.py

Prints retrieval metrics (precision/recall@5, MRR), routing accuracy,
groundedness/hallucination rate, and refusal-correctness against
`eval/gold_set.json`. Requires real ingested data (see above) and a filled-in
`eval/gold_set.json` — not yet run against live data; see the plan's Task 15,
steps 6-7.

## What's implemented

- Ingestion: OpenDota (stats) + Liquipedia (editorial + patch pages), cached and rate-limited.
- Structured stats path: SQLite + precomputed stat cards, live-query fallback for the long tail.
- Hybrid retrieval: dense (fastembed/bge-small, embedded Qdrant) + BM25, score-fused.
- Router: lexical rules first, Gemini Flash fallback for ambiguous queries.
- Grounded generation: strict per-sentence citation enforcement, refusal when ungrounded.
- Eval harness: precision/recall@k, MRR, routing accuracy, hallucination rate, refusal correctness.

## Deliberate deviations from a maximal build (see design.md §3.4, §9)

- No reranker in the slice (hybrid fusion covers exact-name misses at this corpus size).
- Qdrant runs embedded (`QdrantClient(path=...)`), not as a Docker service — avoids an
  infrastructure dependency for a slice this size while keeping the same client API a
  production deployment would use against a real Qdrant server.

## Known gaps (not yet done)

- `eval/gold_set.json` doesn't exist yet, so `eval/run_eval.py` fails with a
  `FileNotFoundError` until it's created — needs a set of real query/expected-answer
  cases written against the ingested data above.

## Verified working (2026-08-01)

- Fast test suite: `pytest` — 61 passed, 2 deselected.
- Model test suite: `pytest -m model` — 2 passed.
- Live ingestion has been run — `data/caster_copilot.sqlite`, `data/chunks.jsonl`,
  and `data/qdrant_local/` are populated from the `DEFAULT_TARGETS` above.
- `uvicorn` server boots and `/ask` returns a grounded, cited answer (both via
  the raw `uvicorn` command and via `scripts/serve.py`).
