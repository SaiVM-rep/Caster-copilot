from dataclasses import dataclass

from caster_copilot.index.qdrant_store import QdrantStore


@dataclass
class FakeChunk:
    chunk_id: str
    text: str
    source: str = "liquipedia"
    entity: str = "Team_Spirit"
    section: str = "Roster"
    patch_version: str | None = None
    url: str | None = None


def _store(tmp_path):
    return QdrantStore(path=str(tmp_path / "qdrant_local"), dimension=4)


def test_query_returns_nearest_by_cosine(tmp_path):
    store = _store(tmp_path)
    chunks = [
        FakeChunk(chunk_id="a", text="chunk a"),
        FakeChunk(chunk_id="b", text="chunk b"),
        FakeChunk(chunk_id="c", text="chunk c"),
    ]
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    store.upsert_chunks(chunks, vectors)

    hits = store.query([0.9, 0.1, 0.0, 0.0], top_k=1)

    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "a"
    assert hits[0]["text"] == "chunk a"
    assert "score" in hits[0]


def test_patch_version_filter_narrows_results(tmp_path):
    store = _store(tmp_path)
    chunks = [
        FakeChunk(chunk_id="old", text="old patch note", patch_version="7.37"),
        FakeChunk(chunk_id="new", text="new patch note", patch_version="7.38"),
    ]
    vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    store.upsert_chunks(chunks, vectors)

    hits = store.query([1.0, 0.0, 0.0, 0.0], top_k=5, patch_version="7.38")

    assert [h["chunk_id"] for h in hits] == ["new"]


def test_upsert_is_idempotent_on_repeated_chunk_ids(tmp_path):
    store = _store(tmp_path)
    chunks = [FakeChunk(chunk_id="a", text="chunk a")]
    vectors = [[1.0, 0.0, 0.0, 0.0]]

    store.upsert_chunks(chunks, vectors)
    store.upsert_chunks(chunks, vectors)

    assert store.count() == 1
