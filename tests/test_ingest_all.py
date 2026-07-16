import json

from caster_copilot.index import stats_db
from caster_copilot.index.qdrant_store import QdrantStore

from scripts.ingest_all import run

HERO_STATS = [{"id": 1, "localized_name": "Invoker", "pro_pick": 10, "pro_win": 6, "pro_ban": 2}]
TEAM_MATCHES = [
    {"match_id": 1, "radiant": True, "radiant_win": True, "start_time": 100,
     "league_name": "L1", "opposing_team_id": 2, "opposing_team_name": "Rival"},
]
WIKITEXT = "== History ==\nThe team formed in 2018 and has won several titles since."


class FakeOpenDota:
    def fetch_hero_stats(self):
        return HERO_STATS

    def fetch_team_matches(self, team_id):
        return TEAM_MATCHES


class FakeLiquipedia:
    def fetch_page_wikitext(self, title):
        return WIKITEXT

    def fetch_patch_page(self, version):
        return "== Hero Updates ==\nInvoker now deals more damage than before."


class FakeEmbedder:
    dimension = 4

    def embed_texts(self, texts):
        return [[0.0, 0.0, 0.0, 0.0] for _ in texts]


def test_run_populates_sqlite_and_qdrant(tmp_path):
    conn = stats_db.get_connection(":memory:")
    store = QdrantStore(path=str(tmp_path / "qdrant_local"), dimension=4)
    targets = {
        "team_ids": {1838315: "Team Spirit"},
        "player_pages": ["Yatoro"],
        "tournament_pages": ["The_International_2026"],
        "patch_versions": ["7.38"],
    }

    stats, chunks = run(FakeOpenDota(), FakeLiquipedia(), conn, FakeEmbedder(), store, targets)

    assert stats["heroes"] == 1
    assert stats["teams"] == 1
    assert stats["chunks"] > 0
    assert len(chunks) == stats["chunks"]
    assert store.count() == stats["chunks"]
    assert stats_db.list_hero_names(conn) == ["Invoker"]
