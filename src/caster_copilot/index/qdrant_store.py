import hashlib
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

COLLECTION_NAME = "caster_copilot_chunks"


def _stable_id(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


class QdrantStore:
    def __init__(self, path: str, dimension: int) -> None:
        self._client = QdrantClient(path=path)
        self._dimension = dimension
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=self._dimension, distance=qmodels.Distance.COSINE
                ),
            )

    def upsert_chunks(self, chunks: list[Any], vectors: list[list[float]]) -> None:
        points = [
            qmodels.PointStruct(
                id=_stable_id(chunk.chunk_id),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "entity": chunk.entity,
                    "section": chunk.section,
                    "patch_version": chunk.patch_version,
                    "url": chunk.url,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        patch_version: str | None = None,
    ) -> list[dict[str, Any]]:
        query_filter = None
        if patch_version is not None:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="patch_version", match=qmodels.MatchValue(value=patch_version)
                    )
                ]
            )
        result = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
        )
        return [{"score": p.score, **p.payload} for p in result.points]

    def count(self) -> int:
        return self._client.count(collection_name=COLLECTION_NAME).count
