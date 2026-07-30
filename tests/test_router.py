from caster_copilot.router import KnownEntities, classify

KNOWN = KnownEntities(
    heroes=["Invoker", "Anti-Mage"],
    teams=["Team Spirit"],
    players=["Yatoro"],
)


class FakeGeminiClient:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[str] = []

    def generate_json(self, prompt: str) -> dict:
        self.calls.append(prompt)
        return self.response


def test_stat_lookup_examples_route_to_stats():
    for query in [
        "What is Invoker's win rate in the current patch?",
        "Show Team Spirit's last 10 results.",
        "What is Yatoro's average GPM on Anti-Mage recently?",
    ]:
        decision = classify(query, KNOWN, client=None)
        assert decision.route == "stats", query
        assert decision.via == "rules"


def test_knowledge_examples_route_to_text():
    for query in [
        "Who is on Team Spirit's current roster, and when did they form?",
        "What is Invoker known for?",
        "Which team does Yatoro play for?",
    ]:
        decision = classify(query, KNOWN, client=None)
        assert decision.route == "text", query
        assert decision.via == "rules", query


def test_patch_example_routes_to_patch():
    decision = classify("What changed for Invoker in the latest patch?", KNOWN, client=None)
    assert decision.route == "patch"


def test_mixed_example_routes_to_mixed():
    decision = classify(
        "Team Spirit has been picking Invoker a lot. Is that a response to the latest patch?",
        KNOWN,
        client=None,
    )
    assert decision.route == "mixed"


def test_entities_extracted_by_category():
    decision = classify("What is Yatoro's average GPM on Anti-Mage recently?", KNOWN, client=None)
    assert decision.entities["player"] == ["Yatoro"]
    assert decision.entities["hero"] == ["Anti-Mage"]


def test_ambiguous_query_falls_back_to_llm():
    client = FakeGeminiClient({"route": "text", "entities": {"hero": [], "team": [], "player": []}})

    decision = classify("What's the deal with the Dota scene lately?", KNOWN, client)

    assert decision.route == "text"
    assert decision.via == "llm"
    assert len(client.calls) == 1
