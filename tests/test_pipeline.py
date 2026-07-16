from caster_copilot.generate import GroundedAnswer
from caster_copilot.index import stats_db
from caster_copilot.pipeline import PipelineDeps, ask
from caster_copilot.retrieve.hybrid import BM25Index
from caster_copilot.router import KnownEntities


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0, 0.0]


class FakeQdrantStore:
    def __init__(self, hits):
        self.hits = hits

    def query(self, vector, top_k=5, patch_version=None):
        return self.hits


class FakeLLMClient:
    def __init__(self, text_response="Answer text. [1]"):
        self.text_response = text_response

    def generate_text(self, prompt):
        return self.text_response

    def generate_json(self, prompt):
        return {"route": "text", "entities": {"hero": [], "team": [], "player": []}}


def _base_deps(hits, llm_client=None):
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(
        conn, [{"id": 1, "localized_name": "Invoker", "pro_pick": 20, "pro_win": 12, "pro_ban": 5}]
    )
    known = KnownEntities(heroes=["Invoker"], teams=[], players=[])
    bm25 = BM25Index.build([])
    return PipelineDeps(
        conn=conn,
        embedder=FakeEmbedder(),
        qdrant_store=FakeQdrantStore(hits),
        bm25_index=bm25,
        llm_client=llm_client or FakeLLMClient(),
        known=known,
        score_threshold=0.1,
    )


def test_stats_route_returns_grounded_answer_without_llm_retrieval_call():
    deps = _base_deps(hits=[])

    response = ask("What is Invoker's win rate in the current patch?", deps)

    assert response["route"] == "stats"
    assert response["grounded"] is True
    assert response["citations"][0]["source"] == "opendota_heroStats"


def test_text_route_uses_hybrid_retrieval_and_generation():
    hits = [
        {"score": 0.9, "chunk_id": "c1", "text": "Team Spirit formed in 2018.",
         "source": "liquipedia", "entity": "Team_Spirit", "section": "History",
         "patch_version": None, "url": "https://liquipedia.net/dota2/Team_Spirit"},
    ]
    deps = _base_deps(hits=hits, llm_client=FakeLLMClient("Team Spirit formed in 2018. [1]"))

    response = ask("What is this hero known for?", deps)

    assert response["route"] == "text"
    assert response["grounded"] is True
    assert len(response["citations"]) == 1


def test_empty_retrieval_refuses():
    deps = _base_deps(hits=[])

    response = ask("What is this hero known for?", deps)

    assert response["grounded"] is False
    assert response["answer"] == "I can't ground that right now."


def test_low_score_below_threshold_refuses():
    hits = [
        {"score": 0.01, "chunk_id": "c1", "text": "Weak match.", "source": "liquipedia",
         "entity": "x", "section": "s", "patch_version": None, "url": None},
    ]
    deps = _base_deps(hits=hits)
    deps.score_threshold = 0.5

    response = ask("What is this hero known for?", deps)

    assert response["grounded"] is False
