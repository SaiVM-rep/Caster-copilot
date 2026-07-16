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

`scripts/ingest_all.py`'s `DEFAULT_TARGETS` ships empty (see the plan's Task 14,
step 7) — fill in real team IDs / Liquipedia page titles / patch version via a
live discovery query before running this against the real APIs.

## Run the API

    .venv/Scripts/python.exe -m uvicorn caster_copilot.main:app --reload

    curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
      -d '{"query": "What is Invoker'\''s win rate in the current patch?"}'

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

- Real live ingestion hasn't been run (`scripts/ingest_all.py`'s `DEFAULT_TARGETS`
  is still empty) — needs a `GEMINI_API_KEY` and a live discovery query against
  OpenDota/Liquipedia to pick current pro teams/players/patch.
- `eval/gold_set.json` doesn't exist yet — depends on the real ingestion above.
- No manual smoke test of the live `uvicorn` server has been run yet.
