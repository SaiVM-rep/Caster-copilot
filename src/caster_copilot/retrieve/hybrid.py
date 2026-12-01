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

    def search(
        self,
        query: str,
        top_k: int,
        patch_version: str | None = None,
        entities: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        candidates = range(len(scores))
        if patch_version is not None:
            # Same filter the dense (Qdrant) side applies, so a patch question
            # can't be answered from unrelated player/tournament text.
            candidates = [i for i in candidates if self.chunks[i].patch_version == patch_version]
        if entities is not None:
            candidates = [i for i in candidates if self.chunks[i].entity in entities]
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {"score": float(scores[i]), **_chunk_payload(self.chunks[i])}
            for i in ranked
            # A page the user named is relevant even if it shares no keyword with
            # the question ("Who won TI 2025?" vs a "Grand final: X defeated Y" passage).
            if scores[i] > 0 or entities is not None
        ]

    def latest_patch_version(self) -> str | None:
        """Newest patch version that has real notes. Liquipedia creates stub pages
        ("{{under construction}}") for brand-new patches; those are skipped."""
        text_len: dict[str, int] = {}
        for c in self.chunks:
            version = getattr(c, "patch_version", None)
            if version:
                text_len[version] = text_len.get(version, 0) + len(c.text)
        substantive = [v for v, n in text_len.items() if n >= MIN_PATCH_TEXT_CHARS]
        candidates = substantive or list(text_len)
        return max(candidates, key=_patch_sort_key) if candidates else None


MIN_PATCH_TEXT_CHARS = 200


_PATCH_RE = re.compile(r"^(\d+)\.(\d+)([a-z]*)$")


def _patch_sort_key(version: str) -> tuple[int, int, str]:
    """'7.42a' > '7.42' > '7.41f'. Unparseable versions sort lowest."""
    m = _PATCH_RE.match(version.strip().lower())
    if not m:
        return (-1, -1, version)
    return (int(m.group(1)), int(m.group(2)), m.group(3))


def _page_aliases(entity: str) -> list[str]:
    """Ways a caster refers to a Liquipedia page: 'The_International/2025' ->
    'The International 2025', 'TI 2025', 'TI2025', 'TI 25'; 'Team_Spirit' -> 'Spirit';
    'Cr1t-' -> 'Cr1t'."""
    from caster_copilot.router import _team_aliases  # local: router imports generate only

    name = re.sub(r"\s*\(Dota 2\)$", "", entity.replace("_", " ")).strip()
    if "/" in name:
        base, sub = name.split("/", 1)
        aliases = [f"{base} {sub}"]
        if base == "The International" and sub.isdigit():
            aliases += [f"TI {sub}", f"TI{sub}", f"TI {sub[2:]}", f"TI{sub[2:]}"]
        if base == "Esports World Cup" and sub.isdigit():
            aliases += [f"EWC {sub}", f"EWC{sub}"]
        return aliases
    aliases = _team_aliases(name)
    stripped = name.rstrip("-")
    if stripped != name and len(stripped) >= 3:
        aliases.append(stripped)
    return aliases


def mentioned_pages(query: str, bm25_index: "BM25Index") -> set[str]:
    """Liquipedia page entities (teams, players, tournaments) the query names."""
    lowered = query.lower()
    found: set[str] = set()
    for entity in {c.entity for c in bm25_index.chunks if not getattr(c, "patch_version", None)}:
        for alias in _page_aliases(entity):
            if re.search(rf"(?<!\w){re.escape(alias.lower())}(?!\w)", lowered):
                found.add(entity)
                break
    return found


# Added to the fused score of chunks from a page the query names, so "Who won TI 2025?"
# reads the TI 2025 page rather than whichever page mentions "international" most.
# Fused scores are 0..1, so a boost of 1.0 ranks named-page passages first while
# still ordering them (and everything else) by relevance.
ENTITY_BOOST = 1.0


def resolve_patch_version(requested: str | None, bm25_index: "BM25Index") -> str | None:
    """Map the router's symbolic "latest" to the newest ingested version.
    Left as "latest" when no patch data exists, so the search finds nothing and refuses."""
    if requested == "latest":
        return bm25_index.latest_patch_version() or requested
    return requested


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
    patch_version = resolve_patch_version(patch_version, bm25_index)
    query_vector = embedder.embed_query(query)
    dense_hits = qdrant_store.query(query_vector, top_k=top_k * 2, patch_version=patch_version)
    lexical_hits = bm25_index.search(query, top_k=top_k * 2, patch_version=patch_version)

    # Pages the question names (teams/players/tournaments): pull their best-matching
    # passages in even if global ranking missed them, then boost them below.
    pages = mentioned_pages(query, bm25_index) if patch_version is None else set()
    if pages:
        seen = {h["chunk_id"] for h in lexical_hits}
        lexical_hits += [
            h for h in bm25_index.search(query, top_k=top_k, entities=pages)
            if h["chunk_id"] not in seen
        ]

    dense_norm = _normalize(dense_hits)
    lexical_norm = _normalize(lexical_hits)
    dense_ids = {h["chunk_id"] for h in dense_hits}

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
        if payload.get("entity") in pages:
            fused += ENTITY_BOOST
        if chunk_id not in dense_ids:
            # Lexical-only hit: its raw BM25 score is unbounded (e.g. 8.4) and would
            # sail past the cosine-scale refusal threshold. Report its lexical share
            # of the fused score instead, which is on the same 0..1 scale.
            payload = {**payload, "score": (1 - dense_weight) * lexical_norm.get(chunk_id, 0.0)}
        merged.append((fused, payload))

    merged.sort(key=lambda pair: pair[0], reverse=True)
    return [payload for _fused, payload in merged[:top_k]]
