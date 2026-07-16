from dataclasses import dataclass

from caster_copilot.retrieve.hybrid import BM25Index, hybrid_search


@dataclass
class FakeChunk:
    chunk_id: str
    text: str
    source: str = "liquipedia"
    entity: str = "Team_Spirit"
    section: str = "Roster"
    patch_version: str | None = None
    url: str | None = None


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0]  # deliberately uninformative -> dense hits won't rank "Yatoro" high


class FakeQdrantStore:
    def __init__(self, hits: list[dict]) -> None:
        self._hits = hits

    def query(self, vector, top_k=5, patch_version=None):
        return self._hits[:top_k]


CHUNKS = [
    FakeChunk(chunk_id="c1", text="The team's carry player is known for aggressive farming patterns."),
    FakeChunk(chunk_id="c2", text="Yatoro is the team's positional 1 carry player."),
    FakeChunk(chunk_id="c3", text="The support duo rotates frequently to create space."),
]


def test_lexical_rescues_exact_name_dense_misses():
    dense_hits = [
        {"score": 0.9, "chunk_id": "c1", "text": CHUNKS[0].text, "source": "liquipedia",
         "entity": "Team_Spirit", "section": "Roster", "patch_version": None, "url": None},
        {"score": 0.8, "chunk_id": "c3", "text": CHUNKS[2].text, "source": "liquipedia",
         "entity": "Team_Spirit", "section": "Roster", "patch_version": None, "url": None},
    ]
    bm25 = BM25Index.build(CHUNKS)
    store = FakeQdrantStore(dense_hits)

    results = hybrid_search("Who plays carry for the team, Yatoro?", FakeEmbedder(), store, bm25, top_k=3)

    chunk_ids = [r["chunk_id"] for r in results]
    assert "c2" in chunk_ids  # exact name match surfaced even though dense missed it


def test_merged_results_are_sorted_by_score_descending():
    dense_hits = [
        {"score": 0.9, "chunk_id": "c1", "text": CHUNKS[0].text, "source": "liquipedia",
         "entity": "Team_Spirit", "section": "Roster", "patch_version": None, "url": None},
    ]
    bm25 = BM25Index.build(CHUNKS)
    store = FakeQdrantStore(dense_hits)

    results = hybrid_search("carry player farming", FakeEmbedder(), store, bm25, top_k=3)

    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_search_returns_empty_for_no_lexical_match():
    bm25 = BM25Index.build(CHUNKS)
    assert bm25.search("completely unrelated query zzz", top_k=3) == []


def test_bm25_tokenization_strips_trailing_punctuation():
    bm25 = BM25Index.build(CHUNKS)
    results = bm25.search("Yatoro?", top_k=3)
    chunk_ids = [r["chunk_id"] for r in results]
    assert "c2" in chunk_ids  # "yatoro?" must still match the clean "yatoro" token


def test_normalize_singleton_result_gets_full_weight_not_zero():
    from caster_copilot.retrieve.hybrid import _normalize

    single = [{"score": 0.9, "chunk_id": "only"}]
    result = _normalize(single)
    assert result["only"] == 1.0


def test_bm25_build_on_empty_corpus_does_not_raise():
    bm25 = BM25Index.build([])
    assert bm25.search("anything", top_k=3) == []
