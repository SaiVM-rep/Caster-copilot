import re
from dataclasses import dataclass
from typing import Any, Protocol

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+")


class EmbedderProtocol(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class VectorStoreProtocol(Protocol):
    def query(
        self, vector: list[float], top_k: int, patch_version: str | None
    ) -> list[dict[str, Any]]: ...


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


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
    _bm25: BM25Okapi | None

    @classmethod
    def build(cls, chunks: list[Any]) -> "BM25Index":
        if not chunks:
            # BM25Okapi divides by corpus size internally and raises
            # ZeroDivisionError on an empty corpus.
            return cls(chunks=chunks, _bm25=None)
        tokenized = [_tokenize(c.text) for c in chunks]
        return cls(chunks=chunks, _bm25=BM25Okapi(tokenized))

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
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
    if hi == lo:
        # Singleton or all-tied: every result is equally the best of this
        # retriever's list, not equally irrelevant — normalizing to 0 would
        # silently discard that retriever's contribution to the fused score.
        return {r["chunk_id"]: 1.0 for r in results}
    span = hi - lo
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

    # Rank by a min-max normalized fused score so dense and lexical scales
    # combine fairly, but expose each hit's own raw retrieval score (not the
    # fused one) — min-max normalization is relative to this result set only,
    # so a lone weak hit would otherwise be reported as a perfect 1.0 and
    # defeat any absolute-confidence threshold downstream.
    merged = []
    for chunk_id, payload in by_id.items():
        fused = dense_weight * dense_norm.get(chunk_id, 0.0) + (1 - dense_weight) * lexical_norm.get(
            chunk_id, 0.0
        )
        merged.append((fused, payload))

    merged.sort(key=lambda pair: pair[0], reverse=True)
    return [payload for _fused, payload in merged[:top_k]]
