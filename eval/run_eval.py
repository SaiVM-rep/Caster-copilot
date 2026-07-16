import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CITATION_RE = re.compile(r"\[(\d+)\]")
_LEADING_CITATION_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")


def precision_recall_at_k(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> tuple[float, float]:
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    precision = hits / k if k else 0.0
    recall = hits / len(relevant_ids) if relevant_ids else 0.0
    return precision, recall


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def hallucination_rate(answer_text: str, citations: list[dict[str, Any]]) -> float:
    # Naive splitting on sentence-ending punctuation leaves a trailing "[n]"
    # citation at the start of the next chunk instead of attached to the
    # sentence it terminates; re-attach it before checking for citations
    # (mirrors caster_copilot.generate._strip_uncited_sentences).
    parts = re.split(r"(?<=[.!?])\s+", answer_text.strip())
    sentences: list[str] = []
    for part in parts:
        m = _LEADING_CITATION_RE.match(part)
        if m and sentences:
            sentences[-1] += f" [{m.group(1)}]"
            remainder = m.group(2)
            if remainder:
                sentences.append(remainder)
        else:
            sentences.append(part)
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return 0.0
    uncited = sum(1 for s in sentences if not CITATION_RE.search(s))
    return uncited / len(sentences)


def evaluate_case(
    case: dict[str, Any], pipeline_response: dict[str, Any], retrieved_chunk_ids: list[str]
) -> dict[str, Any]:
    relevant = set(case.get("expected_sources", []))
    k = 5
    if relevant:
        precision, recall = precision_recall_at_k(retrieved_chunk_ids, relevant, k)
        mrr = reciprocal_rank(retrieved_chunk_ids, relevant)
    else:
        precision = recall = mrr = None

    routing_correct = pipeline_response["route"] == case["expected_route"]
    should_refuse = case["type"] == "ungroundable"
    refusal_correct = (pipeline_response["grounded"] is False) == should_refuse

    return {
        "id": case["id"],
        "precision@5": precision,
        "recall@5": recall,
        "mrr": mrr,
        "routing_correct": routing_correct,
        "refusal_correct": refusal_correct,
        "hallucination_rate": hallucination_rate(
            pipeline_response["answer"], pipeline_response["citations"]
        ),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    def avg(key: str) -> float | None:
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "n_cases": len(results),
        "avg_precision@5": avg("precision@5"),
        "avg_recall@5": avg("recall@5"),
        "avg_mrr": avg("mrr"),
        "routing_accuracy": sum(r["routing_correct"] for r in results) / len(results),
        "refusal_accuracy": sum(r["refusal_correct"] for r in results) / len(results),
        "avg_hallucination_rate": avg("hallucination_rate"),
    }


def run(gold_set_path: Path, ask_fn: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    cases = json.loads(gold_set_path.read_text(encoding="utf-8"))
    results = []
    for case in cases:
        response = ask_fn(case["question"])
        retrieved_ids = [c.get("chunk_id") or c.get("source", "") for c in response["citations"]]
        results.append(evaluate_case(case, response, retrieved_ids))

    summary = summarize(results)
    print(json.dumps({"summary": summary, "results": results}, indent=2))
    return summary


if __name__ == "__main__":
    from caster_copilot import pipeline, wiring

    deps = wiring.build_default_deps()
    run(Path(__file__).parent / "gold_set.json", lambda q: pipeline.ask(q, deps))
