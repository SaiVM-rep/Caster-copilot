from caster_copilot.index import stats_db
from caster_copilot.retrieve.stats_path import answer_stats_query


def _conn_with_fixtures():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(
        conn, [{"id": 1, "localized_name": "Invoker", "pro_pick": 20, "pro_win": 12, "pro_ban": 5}]
    )
    stats_db.load_team_matches(
        conn,
        1838315,
        "Team Spirit",
        [
            {"match_id": 1, "radiant": True, "radiant_win": True, "start_time": 100,
             "league_name": "L1", "opposing_team_id": 2, "opposing_team_name": "Rival"},
        ],
    )
    stats_db.load_player(conn, 777, "Yatoro")
    stats_db.load_match_gpm(conn, match_id=1, account_id=777, hero_id=1, gpm=650, start_time=100)
    return conn


def test_player_and_hero_entities_hit_gpm_card():
    conn = _conn_with_fixtures()
    entities = {"hero": ["Invoker"], "team": [], "player": ["Yatoro"]}

    result = answer_stats_query(entities, conn)

    assert result is not None
    assert "650" in result["answer_facts"][0]
    assert result["citations"][0]["source"] == "opendota_match_details"


def test_hero_only_entity_hits_win_rate_card():
    conn = _conn_with_fixtures()
    entities = {"hero": ["Invoker"], "team": [], "player": []}

    result = answer_stats_query(entities, conn)

    assert result is not None
    assert "60.0%" in result["answer_facts"][0]
    assert result["citations"][0]["source"] == "opendota_heroStats"


def test_team_only_entity_hits_last_n_results():
    conn = _conn_with_fixtures()
    entities = {"hero": [], "team": ["Team Spirit"], "player": []}

    result = answer_stats_query(entities, conn)

    assert result is not None
    assert result["citations"][0]["source"] == "opendota_team_matches"


def test_unknown_entities_return_none():
    conn = _conn_with_fixtures()
    entities = {"hero": [], "team": [], "player": []}

    assert answer_stats_query(entities, conn) is None
