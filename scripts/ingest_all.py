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
from caster_copilot.ingest.liquipedia import LiquipediaClient, PageNotFoundError, page_url
from caster_copilot.ingest.opendota import OpenDotaClient

# Team IDs verified against https://api.opendota.com/api/teams/<id> on 2026-11-30.
# (Earlier IDs 8376696 / 8605863 were actually One Move / Cloud9, and 7119388 is
# Team Spirit, not Gaimin Gladiators — always re-verify when editing this list.)
# Missing Liquipedia pages are skipped with a warning, so extra titles are safe.
DEFAULT_TARGETS: dict[str, Any] = {
    "team_ids": {  # {opendota_team_id: "Team Name"}
        7119388: "Team Spirit",
        2163: "Team Liquid",
        9247354: "Team Falcons",
        8291895: "Tundra Esports",
        8599101: "Gaimin Gladiators",
        8255888: "BetBoom Team",
        9572001: "Team Vision",
        8261500: "Xtreme Gaming",
        2586976: "OG",
        9467224: "Aurora Gaming",
    },
    "team_pages": [
        "Team_Spirit", "Team_Liquid", "Team_Falcons", "Tundra_Esports", "Gaimin_Gladiators",
        "BetBoom_Team", "Team_Vision", "Xtreme_Gaming", "OG", "Aurora_Gaming",
    ],
    "player_pages": [
        "Yatoro", "Collapse", "Nisha", "Miposhka", "Larl", "Malr1ne", "ATF", "Cr1t-",
        "Skiter", "MiCKe", "Insania", "Boxi", "Topson", "Ame",
    ],
    "tournament_pages": [
        "The_International/2026", "The_International/2025", "The_International/2024",
        "Esports_World_Cup/2025", "Riyadh_Masters/2024", "Bali_Major/2023",
    ],
    "patch_versions": ["7.40", "7.41", "7.41f", "7.42", "7.42a"],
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

    # Prefer rendered plain text (templates expanded) over raw wikitext, which on
    # Liquipedia is mostly unexpanded {{templates}}. Clients without it use wikitext.
    fetch_text = getattr(liquipedia, "fetch_page_text", liquipedia.fetch_page_wikitext)

    # Tournament results/prize tables only survive in rendered HTML (1 req / 30s).
    fetch_rendered = getattr(liquipedia, "fetch_rendered_text", fetch_text)

    all_chunks = []
    pages = [(t, fetch_text) for t in targets.get("team_pages", []) + targets["player_pages"]]
    pages += [(t, fetch_rendered) for t in targets["tournament_pages"]]
    for title, fetch in pages:
        try:
            text = fetch(title)
        except PageNotFoundError:
            print(f"WARNING: skipping missing Liquipedia page: {title!r}")
            continue
        all_chunks.extend(
            chunk_mod.chunk_wikitext(text, source="liquipedia", entity=title, url=page_url(title))
        )

    # Patch notes: rendered HTML -> one section per hero/item (keeps "Pudge" attached
    # to Pudge's changes). Slow on purpose: action=parse is limited to 1 req / 30s.
    fetch_patch = getattr(liquipedia, "fetch_patch_text", liquipedia.fetch_patch_page)
    for version in targets["patch_versions"]:
        try:
            text = fetch_patch(version)
        except PageNotFoundError:
            print(f"WARNING: skipping missing Liquipedia patch page: {version!r}")
            continue
        all_chunks.extend(
            chunk_mod.chunk_wikitext(
                text, source="patch_notes", entity=f"patch_{version}", patch_version=version,
                url=page_url(f"Version_{version}"),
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
