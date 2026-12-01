"""Answer-coverage fixes: multi-citations, wider routing keywords, team aliases,
"latest" patch resolution, stats-miss text fallback, Liquipedia redirects."""

import httpx
import pytest
import respx

from caster_copilot.generate import _normalize_citations, generate_answer
from caster_copilot.index import stats_db
from caster_copilot.index.chunk import Chunk
from caster_copilot.ingest.liquipedia import LiquipediaClient
from caster_copilot.pipeline import PipelineDeps, ask
from caster_copilot.retrieve.hybrid import BM25Index, hybrid_search, resolve_patch_version
from caster_copilot.router import KnownEntities, classify_by_rules

RETRIEVED = [
    {"source": "liquipedia", "text": "Yatoro plays for Team Spirit."},
    {"source": "liquipedia", "text": "Team Spirit won TI 2021."},
    {"source": "liquipedia", "text": "Yatoro is a carry."},
]


class _Client:
    def __init__(self, text):
        self.text = text

    def generate_text(self, prompt):
        return self.text


# --- Multi-citations -----------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("A [1, 3].", "A [1][3]."),
        ("A [1,3].", "A [1][3]."),
        ("A [1; 2].", "A [1][2]."),
        ("A [1-3].", "A [1][2][3]."),
        ("A [2].", "A [2]."),  # single citations untouched
    ],
)
def test_normalize_citations(raw, expected):
    assert _normalize_citations(raw) == expected


def test_multi_citation_sentence_is_kept_not_refused():
    result = generate_answer("q", RETRIEVED, _Client("Yatoro plays for Team Spirit [1, 3]."))
    assert result.grounded is True
    assert [c["id"] for c in result.citations] == [1, 3]


def test_trailing_multi_citation_after_period_is_reattached():
    result = generate_answer("q", RETRIEVED, _Client("Yatoro plays for Spirit. [1][3] They won TI. [2]"))
    assert result.grounded is True
    assert "They won TI." in result.answer
    assert {c["id"] for c in result.citations} == {1, 2, 3}


# --- Router keywords & aliases ------------------------------------------------

KNOWN = KnownEntities(
    heroes=["Invoker"],
    teams=["Team Spirit", "Team Falcons", "Gaimin Gladiators", "Team Vision", "Tundra Esports"],
)


@pytest.mark.parametrize(
    "query, route",
    [
        ("How many kills does Invoker average?", "stats"),
        ("What is Invoker's ban rate?", "stats"),
        ("Spirit vs Falcons head to head", "stats"),
        ("What did 7.42 change for Invoker?", "patch"),
        ("Was Invoker buffed?", "patch"),
        ("Tell me about Tundra Esports", "text"),
        ("Who is the captain of Team Spirit?", "text"),
        ("Which tournaments has Falcons won?", "text"),
        ("What are Team Spirit's achievements?", "text"),
    ],
)
def test_wider_keywords_route_without_llm(query, route):
    decision = classify_by_rules(query, KNOWN)
    assert decision is not None, query
    assert decision.route == route, query


def test_team_short_names_resolve_to_canonical():
    decision = classify_by_rules("Show Falcons' last 10 results and GG's record", KNOWN)
    assert decision.entities["team"] == ["Team Falcons", "Gaimin Gladiators"]


def test_ambiguous_alias_vision_is_not_treated_as_team():
    decision = classify_by_rules("Which team has the most vision stats?", KNOWN)
    assert "Team Vision" not in decision.entities["team"]


# --- Patch "latest" ------------------------------------------------------------


def _chunk(cid, text, patch=None):
    return Chunk(chunk_id=cid, text=text, source="patch_notes" if patch else "liquipedia",
                 entity=f"patch_{patch}" if patch else "Yatoro", section="s",
                 patch_version=patch, url=None)


_PAD = " Other heroes adjusted." * 12  # makes each page substantive (not a stub)
CHUNKS = [
    _chunk("p1", "Invoker Quas changed in this version" + _PAD, "7.41f"),
    _chunk("p2", "Invoker Exort damage changed" + _PAD, "7.42a"),
    _chunk("p3", "Invoker reworked talents" + _PAD, "7.42"),
    _chunk("y1", "Yatoro played Invoker and changed lanes"),
]


def test_latest_resolves_to_newest_ingested_version():
    assert resolve_patch_version("latest", BM25Index.build(CHUNKS)) == "7.42a"
    assert resolve_patch_version("7.41f", BM25Index.build(CHUNKS)) == "7.41f"
    assert resolve_patch_version(None, BM25Index.build(CHUNKS)) is None


def test_latest_skips_stub_patch_pages():
    chunks = [
        _chunk("p1", "Invoker Quas changed. " * 30, "7.42"),
        _chunk("p2", "{{under construction}}", "7.42a"),
    ]
    assert resolve_patch_version("latest", BM25Index.build(chunks)) == "7.42"


def test_latest_without_patch_data_stays_symbolic():
    assert resolve_patch_version("latest", BM25Index.build([_chunk("y1", "x")])) == "latest"


class _Embedder:
    def embed_query(self, text):
        return [0.0]


class _RecordingStore:
    def __init__(self):
        self.patch_version = "unset"

    def query(self, vector, top_k=5, patch_version=None):
        self.patch_version = patch_version
        return []


def test_patch_search_filters_both_retrievers_to_latest_version():
    store = _RecordingStore()
    hits = hybrid_search("Invoker changed", _Embedder(), store, BM25Index.build(CHUNKS),
                         patch_version="latest")
    assert store.patch_version == "7.42a"
    assert [h["chunk_id"] for h in hits] == ["p2"]


def test_unfiltered_bm25_search_unchanged():
    ids = {h["chunk_id"] for h in BM25Index.build(CHUNKS).search("Invoker changed", top_k=10)}
    assert {"p1", "p2", "y1"} <= ids


# --- Stats miss falls back to text ----------------------------------------------


class _Store:
    def query(self, vector, top_k=5, patch_version=None):
        return [{"score": 0.8, "chunk_id": "y1", "text": "Yatoro is a carry player.",
                 "source": "liquipedia", "entity": "Yatoro", "section": "s",
                 "patch_version": None, "url": None}]


def test_stats_question_without_stat_card_answers_from_text():
    deps = PipelineDeps(
        conn=stats_db.get_connection(":memory:"), embedder=_Embedder(), qdrant_store=_Store(),
        bm25_index=BM25Index.build([]), llm_client=_Client("Yatoro is a carry player. [1]"),
        known=KnownEntities(), score_threshold=0.1,
    )
    result = ask("What are Yatoro's stats?", deps)
    assert result["route"] == "stats"
    assert result["grounded"] is True


class _PatchStore:
    def __init__(self):
        self.patch_version = "unset"

    def query(self, vector, top_k=5, patch_version=None):
        self.patch_version = patch_version
        return [{"score": 0.8, "chunk_id": "p", "text": "Pudge hook damage reduced.",
                 "source": "patch_notes", "entity": "patch_7.41", "section": "Heroes",
                 "patch_version": patch_version, "url": None}]


@pytest.mark.parametrize(
    "query, expected",
    [("Was Pudge nerfed in 7.41?", "7.41"), ("What changed in 7.41f?", "7.41f"),
     ("What changed in the latest patch?", "7.42")],
)
def test_patch_question_uses_version_named_in_query(query, expected):
    store = _PatchStore()
    deps = PipelineDeps(
        conn=stats_db.get_connection(":memory:"), embedder=_Embedder(), qdrant_store=store,
        bm25_index=BM25Index.build([_chunk("a", "x" * 300, "7.42"), _chunk("b", "y" * 300, "7.41")]),
        llm_client=_Client("Pudge was nerfed. [1]"), known=KnownEntities(), score_threshold=0.1,
    )
    ask(query, deps)
    assert store.patch_version == expected


# --- Liquipedia rendered text -----------------------------------------------------------


def test_fetch_page_text_uses_plain_text_extracts(tmp_path):
    body = {"query": {"pages": {"1": {"pageid": 1, "title": "Version 7.42",
                                      "extract": "== Hero Changes ==\nInvoker: Quas buffed."}}}}
    with respx.mock:
        route = respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=body)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="test")
        assert client.fetch_page_text("7.42") == "== Hero Changes ==\nInvoker: Quas buffed."
        client.close()
    params = route.calls.last.request.url.params
    assert params["prop"] == "extracts"
    assert params["explaintext"] == "1"
    assert params["redirects"] == "1"


def test_fetch_page_text_missing_page_raises(tmp_path):
    from caster_copilot.ingest.liquipedia import PageNotFoundError

    body = {"query": {"pages": {"-1": {"title": "Nope", "missing": ""}}}}
    with respx.mock:
        respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=body)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="test")
        with pytest.raises(PageNotFoundError):
            client.fetch_page_text("Nope")
        client.close()


# --- Liquipedia redirects -----------------------------------------------------------


def test_liquipedia_requests_follow_redirects(tmp_path):
    body = {"query": {"pages": {"1": {"pageid": 1, "title": "Version 7.42",
                                      "revisions": [{"*": "== General ==\nText"}]}}}}
    with respx.mock:
        route = respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=body)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="test")
        assert client.fetch_patch_page("7.42") == "== General ==\nText"
        client.close()
    assert route.calls.last.request.url.params["redirects"] == "1"
