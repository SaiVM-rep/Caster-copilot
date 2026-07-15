# tests/test_stats_db.py
from caster_copilot.index import stats_db

HERO_STATS_FIXTURE = [
    {"id": 1, "localized_name": "Anti-Mage", "pro_pick": 40, "pro_win": 20, "pro_ban": 10},
]

TEAM_MATCHES_FIXTURE = [
    {  # this team played radiant and radiant won -> this team won
        "match_id": 111, "radiant": True, "radiant_win": True,
        "start_time": 100, "league_name": "L1",
        "opposing_team_id": 99, "opposing_team_name": "Rival",
    },
    {  # this team played dire and radiant won -> this team lost
        "match_id": 112, "radiant": False, "radiant_win": True,
        "start_time": 200, "league_name": "L1",
        "opposing_team_id": 99, "opposing_team_name": "Rival",
    },
]


def test_hero_win_rate_card_computes_ratio():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, HERO_STATS_FIXTURE)

    card = stats_db.hero_win_rate_card(conn, "Anti-Mage")

    assert card is not None
    assert card["hero"] == "Anti-Mage"
    assert card["win_rate"] == 0.5
    assert card["pick_rate"] == 40
    assert card["source"] == "opendota_heroStats"
    assert card["as_of"]


def test_hero_win_rate_card_missing_hero_returns_none():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, HERO_STATS_FIXTURE)

    assert stats_db.hero_win_rate_card(conn, "Nonexistent Hero") is None


def test_team_last_n_results_computes_win_loss_and_orders_by_recency():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_team_matches(conn, 1838315, "Test Team", TEAM_MATCHES_FIXTURE)

    result = stats_db.team_last_n_results(conn, "Test Team", n=10)

    assert result is not None
    assert result["team"] == "Test Team"
    assert [r["match_id"] for r in result["results"]] == [112, 111]  # most recent first
    assert result["results"][0]["won"] is False  # match 112: dire, radiant won -> loss
    assert result["results"][1]["won"] is True   # match 111: radiant, radiant won -> win


def test_player_hero_gpm_card_averages_recent_matches():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, HERO_STATS_FIXTURE)
    stats_db.load_player(conn, 777, "TestPlayer")
    stats_db.load_match_gpm(conn, match_id=111, account_id=777, hero_id=1, gpm=600, start_time=100)
    stats_db.load_match_gpm(conn, match_id=112, account_id=777, hero_id=1, gpm=700, start_time=200)

    card = stats_db.player_hero_gpm_card(conn, "TestPlayer", "Anti-Mage")

    assert card is not None
    assert card["player"] == "TestPlayer"
    assert card["hero"] == "Anti-Mage"
    assert card["avg_gpm"] == 650
    assert card["n_matches"] == 2
    assert card["source"] == "opendota_match_details"


def test_list_known_names():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, HERO_STATS_FIXTURE)
    stats_db.load_team_matches(conn, 1838315, "Test Team", TEAM_MATCHES_FIXTURE)
    stats_db.load_player(conn, 777, "TestPlayer")

    assert stats_db.list_hero_names(conn) == ["Anti-Mage"]
    assert stats_db.list_team_names(conn) == ["Test Team"]
    assert stats_db.list_player_names(conn) == ["TestPlayer"]
