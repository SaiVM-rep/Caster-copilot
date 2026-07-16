from caster_copilot.generate import build_context_block, generate_answer

RETRIEVED = [
    {"source": "opendota_heroStats", "text": "Invoker win rate: 60.0% (patch current)"},
    {"source": "liquipedia", "text": "Team Spirit formed in 2018.", "url": "https://liquipedia.net/dota2/Team_Spirit"},
]


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[str] = []

    def generate_text(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


class SpyClient:
    def __init__(self) -> None:
        self.called = False

    def generate_text(self, prompt: str) -> str:
        self.called = True
        return "should not be reached"


def test_build_context_block_numbers_sources():
    context, citations = build_context_block(RETRIEVED)
    assert "[1]" in context and "[2]" in context
    assert citations[0]["id"] == 1
    assert citations[1]["id"] == 2


def test_fully_cited_answer_is_grounded():
    client = FakeClient("Invoker's win rate is 60.0% this patch. [1] Team Spirit formed in 2018. [2]")
    result = generate_answer("Tell me about Invoker and Team Spirit", RETRIEVED, client)

    assert result.grounded is True
    assert len(result.citations) == 2


def test_uncited_sentence_is_stripped():
    client = FakeClient(
        "Invoker's win rate is 60.0% this patch. [1] I also think Invoker is really fun to play."
    )
    result = generate_answer("Tell me about Invoker", RETRIEVED, client)

    assert result.grounded is True
    assert "really fun to play" not in result.answer
    assert len(result.citations) == 1


def test_not_grounded_signal_triggers_refusal():
    client = FakeClient("NOT_GROUNDED")
    result = generate_answer("What is the airspeed of a swallow?", RETRIEVED, client)

    assert result.grounded is False
    assert result.answer == "I can't ground that right now."
    assert result.citations == []


def test_empty_retrieval_refuses_without_calling_client():
    client = SpyClient()
    result = generate_answer("Some question", [], client)

    assert result.grounded is False
    assert client.called is False
