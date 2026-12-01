import re
from dataclasses import dataclass
from typing import Any

from caster_copilot import generate as generate_mod
from caster_copilot.retrieve import hybrid, stats_path
from caster_copilot.router import KnownEntities, RouteDecision, classify

_PATCH_IN_QUERY_RE = re.compile(r"\b(7\.\d{2}[a-z]?)\b", re.IGNORECASE)

REFUSAL = generate_mod.GroundedAnswer(
    answer="I can't ground that right now.", citations=[], grounded=False
)


@dataclass
class PipelineDeps:
    conn: Any
    embedder: Any
    qdrant_store: Any
    bm25_index: Any
    llm_client: Any
    known: KnownEntities
    score_threshold: float = 0.35


def ask(query: str, deps: PipelineDeps, extractive_fallback: bool = False) -> dict[str, Any]:
    """Answer a query. If every LLM model is unavailable: with
    extractive_fallback=False (default — used by /ask and eval) LLMUnavailableError
    propagates; with True the retrieved sources are quoted verbatim instead.
    `answered_by` is the model name, "sources", or "none" (refused)."""
    decision: RouteDecision = classify(query, deps.known, deps.llm_client)

    retrieved: list[dict[str, Any]] = []

    if decision.route in ("stats", "mixed"):
        stats_result = stats_path.answer_stats_query(
            decision.entities, deps.conn, last_n=stats_path.last_n_from_query(query)
        )
        if stats_result:
            retrieved.append(
                {
                    "source": stats_result["citations"][0]["source"],
                    "text": "; ".join(stats_result["answer_facts"]),
                    "as_of": stats_result["citations"][0]["as_of"],
                    "score": 1.0,
                }
            )

    # A stats question with no matching stat card (e.g. a player we hold no stats for)
    # still gets a chance at an answer from the editorial text instead of refusing outright.
    stats_missed = decision.route == "stats" and not retrieved

    if decision.route in ("text", "patch", "mixed") or stats_missed:
        patch_version = None
        if decision.route == "patch":
            # "Was X nerfed in 7.41?" must search 7.41, not whatever is newest.
            named = _PATCH_IN_QUERY_RE.search(query)
            patch_version = named.group(1).lower() if named else "latest"
        hits = hybrid.hybrid_search(
            query, deps.embedder, deps.qdrant_store, deps.bm25_index, patch_version=patch_version
        )
        retrieved.extend(hits)

    if not retrieved:
        return _as_response(decision, REFUSAL, "none")

    top_score = max((r.get("score", 1.0) for r in retrieved), default=0.0)
    if top_score < deps.score_threshold:
        return _as_response(decision, REFUSAL, "none")

    try:
        grounded = generate_mod.generate_answer(query, retrieved, deps.llm_client)
    except generate_mod.LLMUnavailableError:
        if not extractive_fallback:
            raise
        return _as_response(decision, generate_mod.extractive_answer(retrieved), "sources")

    answered_by = getattr(deps.llm_client, "last_model", None) or "llm"
    return _as_response(decision, grounded, answered_by if grounded.grounded else "none")


def _as_response(
    decision: RouteDecision, grounded: generate_mod.GroundedAnswer, answered_by: str
) -> dict[str, Any]:
    return {
        "answer": grounded.answer,
        "citations": grounded.citations,
        "route": decision.route,
        "grounded": grounded.grounded,
        "answered_by": answered_by,
    }
