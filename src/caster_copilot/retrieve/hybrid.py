from dataclasses import dataclass
from typing import Any, Protocol

from rank_bm25 import BM25Okapi


class EmbedderProtocol(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class VectorStoreProtocol(Protocol):
    def query(
        self, vector: list[float], top_k: int, patch_version: str | None
    ) -> list[dict[str, Any]]: ...


def _chunk_payload(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "entity": chunk.entity,
        "section": chunk.section,
        "patch_version": chunk.patch_version,
        "url": chunk.url,
    }


@dataclass
class BM25Index:
    chunks: list[Any]
    _bm25: BM25Okapi

    @classmethod
    def build(cls, chunks: list[Any]) -> "BM25Index":
        tokenized = [c.text.lower().split() for c in chunks]
        return cls(chunks=chunks, _bm25=BM25Okapi(tokenized))

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {"score": float(scores[i]), **_chunk_payload(self.chunks[i])}
            for i in ranked
            if scores[i] > 0
        ]


def _normalize(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {}
    scores = [r["score"] for r in results]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    return {r["chunk_id"]: (r["score"] - lo) / span for r in results}


def hybrid_search(
    query: str,
    embedder: EmbedderProtocol,
    qdrant_store: VectorStoreProtocol,
    bm25_index: BM25Index,
    top_k: int = 5,
    patch_version: str | None = None,
    dense_weight: float = 0.6,
) -> list[dict[str, Any]]:
    query_vector = embedder.embed_query(query)
    dense_hits = qdrant_store.query(query_vector, top_k=top_k * 2, patch_version=patch_version)
    lexical_hits = bm25_index.search(query, top_k=top_k * 2)

    dense_norm = _normalize(dense_hits)
    lexical_norm = _normalize(lexical_hits)

    by_id: dict[str, dict[str, Any]] = {}
    for hit in dense_hits + lexical_hits:
        by_id.setdefault(hit["chunk_id"], hit)

    merged = []
    for chunk_id, payload in by_id.items():
        score = dense_weight * dense_norm.get(chunk_id, 0.0) + (1 - dense_weight) * lexical_norm.get(
            chunk_id, 0.0
        )
        merged.append({**payload, "score": score})

    merged.sort(key=lambda r: r["score"], reverse=True)
    return merged[:top_k]
