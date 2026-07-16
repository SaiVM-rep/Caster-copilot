from fastapi.testclient import TestClient

from caster_copilot.api import create_app
from caster_copilot.index import stats_db
from caster_copilot.pipeline import PipelineDeps
from caster_copilot.retrieve.hybrid import BM25Index
from caster_copilot.router import KnownEntities


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0]


class FakeQdrantStore:
    def query(self, vector, top_k=5, patch_version=None):
        return []


class FakeLLMClient:
    def generate_text(self, prompt):
        return "NOT_GROUNDED"

    def generate_json(self, prompt):
        return {"route": "text", "entities": {"hero": [], "team": [], "player": []}}


def _client():
    conn = stats_db.get_connection(":memory:")
    deps = PipelineDeps(
        conn=conn,
        embedder=FakeEmbedder(),
        qdrant_store=FakeQdrantStore(),
        bm25_index=BM25Index.build([]),
        llm_client=FakeLLMClient(),
        known=KnownEntities(),
    )
    app = create_app(deps)
    return TestClient(app)


def test_health_endpoint():
    response = _client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_endpoint_returns_expected_shape():
    response = _client().post("/ask", json={"query": "What is this hero known for?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"answer", "citations", "route", "grounded"}
    assert body["grounded"] is False  # no retrieval hits configured -> refusal
