"""Ingests a real, public subset of Dota 2 pro-scene data for Caster Copilot.

Targets (team IDs, player/tournament page titles, patch versions) are kept in
one place below. Team IDs should be looked up live via a discovery query
against OpenDota's /proMatches and /teams endpoints (see the plan's Task 14
step notes) rather than guessed, since the pro scene changes roster/rankings
over time.
"""
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from caster_copilot import config
from caster_copilot.index import chunk as chunk_mod
from caster_copilot.index import stats_db
from caster_copilot.index.embed import Embedder
from caster_copilot.index.qdrant_store import QdrantStore
from caster_copilot.ingest.liquipedia import LiquipediaClient, PageNotFoundError
from caster_copilot.ingest.opendota import OpenDotaClient

# NOTE: fill in real, current values before running against live APIs.
# See the plan's Task 14 discovery step for the command used to find these.
DEFAULT_TARGETS: dict[str, Any] = {
    "team_ids": {
        8376696: "Team Falcons",
        8291895: "Tundra Esports",
        7119388: "Gaimin Gladiators",
        2163: "Team Liquid",
        8605863: "BetBoom Team",},  # {opendota_team_id: "Liquipedia Team Name"}
    "player_pages": ["Yatoro", "Collapse", "Nisha"],  # Liquipedia page titles, e.g. "Yatoro"
    "tournament_pages": ["The_International/2024", "Bali_Major/2023"],  # Liquipedia page titles, e.g. "The_International/2026"
    "patch_versions": ["7.37", "7.37d"],  # e.g. ["7.38"]
}


def run(
    opendota: Any,
    liquipedia: Any,
    conn: Any,
    embedder: Any,
    store: Any,
    targets: dict[str, Any],
) -> tuple[dict[str, int], list[chunk_mod.Chunk]]:
    hero_stats = opendota.fetch_hero_stats()
    stats_db.load_hero_stats(conn, hero_stats)

    for team_id, team_name in targets["team_ids"].items():
        matches = opendota.fetch_team_matches(team_id)
        stats_db.load_team_matches(conn, team_id, team_name, matches)

    all_chunks = []
    for title in targets["player_pages"] + targets["tournament_pages"]:
        try:
            text = liquipedia.fetch_page_wikitext(title)
        except PageNotFoundError:
            print(f"WARNING: skipping missing Liquipedia page: {title!r}")
            continue
        all_chunks.extend(chunk_mod.chunk_wikitext(text, source="liquipedia", entity=title))

    for version in targets["patch_versions"]:
        try:
            text = liquipedia.fetch_patch_page(version)
        except PageNotFoundError:
            print(f"WARNING: skipping missing Liquipedia patch page: {version!r}")
            continue
        all_chunks.extend(
            chunk_mod.chunk_wikitext(
                text, source="patch_notes", entity=f"patch_{version}", patch_version=version
            )
        )

    if all_chunks:
        vectors = embedder.embed_texts([c.text for c in all_chunks])
        store.upsert_chunks(all_chunks, vectors)

    stats = {
        "heroes": len(hero_stats),
        "teams": len(targets["team_ids"]),
        "chunks": len(all_chunks),
    }
    return stats, all_chunks


def _persist_chunks_jsonl(chunks: list[chunk_mod.Chunk]) -> None:
    path = config.DATA_DIR / "chunks.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(chunk_mod.chunk_to_dict(c)) + "\n")


def main() -> None:
    conn = stats_db.get_connection(config.SQLITE_PATH)
    opendota = OpenDotaClient(cache_dir=config.CACHE_DIR / "opendota")
    liquipedia = LiquipediaClient(
        cache_dir=config.CACHE_DIR / "liquipedia", user_agent=config.LIQUIPEDIA_USER_AGENT
    )
    embedder = Embedder(config.EMBED_MODEL_NAME)
    store = QdrantStore(config.QDRANT_PATH, dimension=embedder.dimension)

    stats, chunks = run(opendota, liquipedia, conn, embedder, store, DEFAULT_TARGETS)
    _persist_chunks_jsonl(chunks)
    print(f"Ingested: {stats}")

    opendota.close()
    liquipedia.close()


if __name__ == "__main__":
    main()
