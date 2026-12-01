"""Gemini outage handling: transient errors retry, then degrade gracefully
instead of surfacing as HTTP 500."""

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from caster_copilot import pipeline
from caster_copilot.api import create_app
from caster_copilot.generate import GeminiClient, LLMUnavailableError
from caster_copilot.index import stats_db
from caster_copilot.pipeline import PipelineDeps
from caster_copilot.retrieve.hybrid import BM25Index
from caster_copilot.router import KnownEntities, classify


def _api_error(code: int) -> genai_errors.APIError:
    status = {503: "UNAVAILABLE", 429: "RESOURCE_EXHAUSTED", 404: "NOT_FOUND"}[code]
    body = {"error": {"code": code, "message": "boom", "status": status}}
    cls = genai_errors.ServerError if code >= 500 else genai_errors.ClientError
    return cls(code, body)


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models_called: list[str] = []

    def generate_content(self, model, contents):
        self.calls += 1
        self.models_called.append(model)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeResponse(outcome)


class _FakeGenaiClient:
    def __init__(self, outcomes):
        self.models = _FakeModels(outcomes)


def _gemini(outcomes, max_retries=3, fallback_models=()):
    sleeps: list[float] = []
    fake = _FakeGenaiClient(outcomes)
    client = GeminiClient(
        api_key="x",
        model_name="m",
        max_retries=max_retries,
        sleep=sleeps.append,
        client=fake,
        fallback_models=fallback_models,
    )
    return client, fake, sleeps


# --- Backup model -----------------------------------------------------------


def test_primary_success_records_primary_model_and_skips_backup():
    client, fake, _ = _gemini(["hi"], fallback_models=["backup"])
    assert client.generate_text("p") == "hi"
    assert fake.models.models_called == ["m"]
    assert client.last_model == "m"


def test_backup_model_used_when_primary_exhausted():
    client, fake, _ = _gemini([_api_error(503), _api_error(503), "from backup"],
                              max_retries=1, fallback_models=["backup"])
    assert client.generate_text("p") == "from backup"
    assert fake.models.models_called == ["m", "m", "backup"]
    assert client.last_model == "backup"


def test_all_models_exhausted_raises_llm_unavailable():
    client, fake, _ = _gemini([_api_error(503)] * 4, max_retries=1, fallback_models=["backup"])
    with pytest.raises(LLMUnavailableError):
        client.generate_text("p")
    assert fake.models.models_called == ["m", "m", "backup", "backup"]


def test_permanent_error_on_primary_does_not_try_backup():
    client, fake, _ = _gemini([_api_error(404)], fallback_models=["backup"])
    with pytest.raises(genai_errors.ClientError):
        client.generate_text("p")
    assert fake.models.models_called == ["m"]


# --- GeminiClient retry -----------------------------------------------------


def test_success_first_try_does_not_sleep():
    client, fake, sleeps = _gemini(["hi"])
    assert client.generate_text("p") == "hi"
    assert fake.models.calls == 1
    assert sleeps == []


def test_transient_503_is_retried_then_succeeds():
    client, fake, sleeps = _gemini([_api_error(503), _api_error(429), "ok"])
    assert client.generate_text("p") == "ok"
    assert fake.models.calls == 3
    assert sleeps == [1.0, 2.0]  # exponential backoff


def test_persistent_503_raises_llm_unavailable_after_retries():
    client, fake, _ = _gemini([_api_error(503)] * 4, max_retries=3)
    with pytest.raises(LLMUnavailableError):
        client.generate_text("p")
    assert fake.models.calls == 4  # 1 attempt + 3 retries


def test_timeout_is_treated_as_transient():
    client, fake, _ = _gemini([httpx.ReadTimeout("slow"), "ok"])
    assert client.generate_text("p") == "ok"
    assert fake.models.calls == 2


def test_persistent_timeout_raises_llm_unavailable():
    client, _, _ = _gemini([httpx.ReadTimeout("slow")] * 3, max_retries=2)
    with pytest.raises(LLMUnavailableError):
        client.generate_text("p")


def test_non_transient_error_is_not_retried_or_wrapped():
    client, fake, sleeps = _gemini([_api_error(404)])
    with pytest.raises(genai_errors.ClientError):
        client.generate_text("p")
    assert fake.models.calls == 1
    assert sleeps == []


# --- Router fallback --------------------------------------------------------


class _FailingRouterClient:
    def __init__(self, exc):
        self.exc = exc

    def generate_json(self, prompt):
        raise self.exc


@pytest.mark.parametrize(
    "exc", [LLMUnavailableError("down"), ValueError("bad json"), KeyError("route")]
)
def test_router_falls_back_to_text_when_llm_classifier_fails(exc):
    known = KnownEntities(heroes=["Invoker"])
    # No routing keywords in this query, so the rules defer to the (failing) LLM.
    decision = classify("Invoker these days?", known, _FailingRouterClient(exc))

    assert decision.route == "text"
    assert decision.via == "fallback"
    assert decision.entities["hero"] == ["Invoker"]


# --- API maps outage to 503 -------------------------------------------------


class _Embedder:
    def embed_query(self, text):
        return [0.0]


class _Store:
    def query(self, vector, top_k=5, patch_version=None):
        return [{"score": 0.9, "chunk_id": "c1", "text": "Some fact.", "source": "liquipedia",
                 "entity": "x", "section": "s", "patch_version": None, "url": None}]


class _DownLLM:
    def generate_text(self, prompt):
        raise LLMUnavailableError("Gemini unavailable")

    def generate_json(self, prompt):
        raise LLMUnavailableError("Gemini unavailable")


def _deps(llm_client):
    return PipelineDeps(
        conn=stats_db.get_connection(":memory:"),
        embedder=_Embedder(),
        qdrant_store=_Store(),
        bm25_index=BM25Index.build([]),
        llm_client=llm_client,
        known=KnownEntities(),
        score_threshold=0.1,
    )


class _UpLLM:
    last_model = "gemini-test"

    def generate_text(self, prompt):
        return "Some fact. [1]"

    def generate_json(self, prompt):
        return {"route": "text", "entities": {"hero": [], "team": [], "player": []}}


def test_ask_returns_503_not_500_when_llm_unavailable():
    response = TestClient(create_app(_deps(_DownLLM()))).post(
        "/ask", json={"query": "Who is known for this?"}
    )

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


# --- Extractive (sources-only) fallback ---------------------------------------


def test_pipeline_default_still_raises_when_llm_down():
    with pytest.raises(LLMUnavailableError):
        pipeline.ask("Who is known for this?", _deps(_DownLLM()))


def test_pipeline_extractive_fallback_answers_from_sources_verbatim():
    result = pipeline.ask("Who is known for this?", _deps(_DownLLM()), extractive_fallback=True)

    assert result["grounded"] is True
    assert result["answered_by"] == "sources"
    assert "Some fact." in result["answer"] and "[1]" in result["answer"]
    assert result["citations"][0]["id"] == 1


def test_pipeline_reports_model_that_answered():
    result = pipeline.ask("Who is known for this?", _deps(_UpLLM()))
    assert result["answered_by"] == "gemini-test"


def test_web_api_returns_sources_answer_when_llm_down():
    response = TestClient(create_app(_deps(_DownLLM()))).post(
        "/api/ask", json={"query": "Who is known for this?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answered_by"] == "sources"
    assert body["grounded"] is True
    assert isinstance(body["elapsed_ms"], int)


def test_legacy_ask_contract_unchanged_on_success():
    response = TestClient(create_app(_deps(_UpLLM()))).post(
        "/ask", json={"query": "Who is known for this?"}
    )
    assert set(response.json().keys()) == {"answer", "citations", "route", "grounded"}


def test_root_serves_web_page():
    response = TestClient(create_app(_deps(_UpLLM()))).get("/")
    assert response.status_code == 200
    assert "Caster Copilot" in response.text
