from eval.run_eval import (
    evaluate_case,
    hallucination_rate,
    precision_recall_at_k,
    reciprocal_rank,
    summarize,
)


def test_precision_recall_at_k():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d", "z"}

    precision, recall = precision_recall_at_k(retrieved, relevant, k=5)

    assert precision == 2 / 5
    assert recall == 2 / 3


def test_reciprocal_rank_finds_first_relevant():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == 1 / 3
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_hallucination_rate_counts_uncited_sentences():
    answer = "Invoker's win rate is 60%. [1] I personally love this hero."
    assert hallucination_rate(answer, citations=[{"id": 1}]) == 0.5


def test_hallucination_rate_zero_when_fully_cited():
    answer = "Invoker's win rate is 60%. [1]"
    assert hallucination_rate(answer, citations=[{"id": 1}]) == 0.0


def test_evaluate_case_flags_routing_and_refusal_correctness():
    case = {
        "id": "q1", "type": "stat", "expected_route": "stats",
        "expected_sources": ["opendota_heroStats"],
    }
    response = {
        "route": "stats", "grounded": True,
        "answer": "Invoker's win rate is 60%. [1]",
        "citations": [{"id": 1, "source": "opendota_heroStats"}],
    }

    result = evaluate_case(case, response, retrieved_chunk_ids=["opendota_heroStats"])

    assert result["routing_correct"] is True
    assert result["refusal_correct"] is True


def test_evaluate_case_ungroundable_expects_refusal():
    case = {"id": "q2", "type": "ungroundable", "expected_route": "text", "expected_sources": []}
    response = {"route": "text", "grounded": False, "answer": "I can't ground that right now.", "citations": []}

    result = evaluate_case(case, response, retrieved_chunk_ids=[])

    assert result["refusal_correct"] is True


def test_summarize_averages_and_routing_accuracy():
    results = [
        {"precision@5": 1.0, "recall@5": 1.0, "mrr": 1.0, "routing_correct": True,
         "refusal_correct": True, "hallucination_rate": 0.0},
        {"precision@5": 0.0, "recall@5": 0.0, "mrr": 0.0, "routing_correct": False,
         "refusal_correct": True, "hallucination_rate": 0.5},
    ]
    summary = summarize(results)

    assert summary["n_cases"] == 2
    assert summary["avg_precision@5"] == 0.5
    assert summary["routing_accuracy"] == 0.5
    assert summary["refusal_accuracy"] == 1.0
