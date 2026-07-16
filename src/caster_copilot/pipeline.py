from dataclasses import dataclass
from typing import Any

from caster_copilot import generate as generate_mod
from caster_copilot.retrieve import hybrid, stats_path
from caster_copilot.router import KnownEntities, RouteDecision, classify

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


def ask(query: str, deps: PipelineDeps) -> dict[str, Any]:
    decision: RouteDecision = classify(query, deps.known, deps.llm_client)

    retrieved: list[dict[str, Any]] = []

    if decision.route in ("stats", "mixed"):
        stats_result = stats_path.answer_stats_query(decision.entities, deps.conn)
        if stats_result:
            retrieved.append(
                {
                    "source": stats_result["citations"][0]["source"],
                    "text": "; ".join(stats_result["answer_facts"]),
                    "as_of": stats_result["citations"][0]["as_of"],
                    "score": 1.0,
                }
            )

    if decision.route in ("text", "patch", "mixed"):
        patch_version = "latest" if decision.route == "patch" else None
        hits = hybrid.hybrid_search(
            query, deps.embedder, deps.qdrant_store, deps.bm25_index, patch_version=patch_version
        )
        retrieved.extend(hits)

    if not retrieved:
        return _as_response(decision, REFUSAL)

    top_score = max((r.get("score", 1.0) for r in retrieved), default=0.0)
    if top_score < deps.score_threshold:
        return _as_response(decision, REFUSAL)

    grounded = generate_mod.generate_answer(query, retrieved, deps.llm_client)
    return _as_response(decision, grounded)


def _as_response(decision: RouteDecision, grounded: generate_mod.GroundedAnswer) -> dict[str, Any]:
    return {
        "answer": grounded.answer,
        "citations": grounded.citations,
        "route": decision.route,
        "grounded": grounded.grounded,
    }
