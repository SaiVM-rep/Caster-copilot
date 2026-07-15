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


def test_player_hero_gpm_card_only_averages_last_n_matches():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, HERO_STATS_FIXTURE)
    stats_db.load_player(conn, 777, "TestPlayer")
    stats_db.load_match_gpm(conn, match_id=1, account_id=777, hero_id=1, gpm=100, start_time=100)
    stats_db.load_match_gpm(conn, match_id=2, account_id=777, hero_id=1, gpm=100, start_time=200)
    stats_db.load_match_gpm(conn, match_id=3, account_id=777, hero_id=1, gpm=100, start_time=300)
    stats_db.load_match_gpm(conn, match_id=4, account_id=777, hero_id=1, gpm=900, start_time=400)
    stats_db.load_match_gpm(conn, match_id=5, account_id=777, hero_id=1, gpm=900, start_time=500)

    card = stats_db.player_hero_gpm_card(conn, "TestPlayer", "Anti-Mage", n=2)

    assert card is not None
    assert card["n_matches"] == 2
    assert card["avg_gpm"] == 900  # only the 2 most recent matches (start_time 400, 500)


def test_team_last_n_results_preserves_both_teams_on_shared_match():
    conn = stats_db.get_connection(":memory:")
    team_a_view = [
        {"match_id": 500, "radiant": True, "radiant_win": True, "start_time": 100,
         "league_name": "L1", "opposing_team_id": 2, "opposing_team_name": "Team B"},
    ]
    team_b_view = [
        {"match_id": 500, "radiant": False, "radiant_win": True, "start_time": 100,
         "league_name": "L1", "opposing_team_id": 1, "opposing_team_name": "Team A"},
    ]
    stats_db.load_team_matches(conn, 1, "Team A", team_a_view)
    stats_db.load_team_matches(conn, 2, "Team B", team_b_view)

    team_a = stats_db.team_last_n_results(conn, "Team A")
    team_b = stats_db.team_last_n_results(conn, "Team B")

    assert team_a is not None and team_a["results"][0]["match_id"] == 500
    assert team_b is not None and team_b["results"][0]["match_id"] == 500
    assert team_a["results"][0]["won"] is True   # Team A played radiant, radiant won
    assert team_b["results"][0]["won"] is False  # Team B played dire, radiant won


def test_team_last_n_results_as_of_reflects_load_time_not_query_time():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_team_matches(conn, 1838315, "Test Team", TEAM_MATCHES_FIXTURE)

    first = stats_db.team_last_n_results(conn, "Test Team")
    second = stats_db.team_last_n_results(conn, "Test Team")

    assert first["as_of"] == second["as_of"]  # same load -> stable as_of, not "now" per call
