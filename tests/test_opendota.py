import httpx
import respx

from caster_copilot.ingest.opendota import OpenDotaClient

HERO_STATS_FIXTURE = [
    {"id": 1, "localized_name": "Anti-Mage", "pro_pick": 40, "pro_win": 22, "pro_ban": 10},
    {"id": 2, "localized_name": "Axe", "pro_pick": 15, "pro_win": 5, "pro_ban": 3},
]

TEAM_MATCHES_FIXTURE = [
    {
        "match_id": 111,
        "radiant": True,
        "radiant_win": True,
        "start_time": 1750000000,
        "league_name": "Test League",
        "opposing_team_id": 99,
        "opposing_team_name": "Rival Team",
    },
]

MATCH_DETAILS_FIXTURE = {
    "match_id": 111,
    "players": [
        {"account_id": 777, "hero_id": 1, "gold_per_min": 620},
        {"account_id": 888, "hero_id": 2, "gold_per_min": 410},
    ],
}


def test_fetch_hero_stats(tmp_path):
    with respx.mock:
        respx.get("https://api.opendota.com/api/heroStats").mock(
            return_value=httpx.Response(200, json=HERO_STATS_FIXTURE)
        )
        client = OpenDotaClient(cache_dir=tmp_path)
        result = client.fetch_hero_stats()
        client.close()

    assert result == HERO_STATS_FIXTURE


def test_fetch_team_matches(tmp_path):
    with respx.mock:
        respx.get("https://api.opendota.com/api/teams/1838315/matches").mock(
            return_value=httpx.Response(200, json=TEAM_MATCHES_FIXTURE)
        )
        client = OpenDotaClient(cache_dir=tmp_path)
        result = client.fetch_team_matches(1838315)
        client.close()

    assert result == TEAM_MATCHES_FIXTURE


def test_fetch_match_details(tmp_path):
    with respx.mock:
        respx.get("https://api.opendota.com/api/matches/111").mock(
            return_value=httpx.Response(200, json=MATCH_DETAILS_FIXTURE)
        )
        client = OpenDotaClient(cache_dir=tmp_path)
        result = client.fetch_match_details(111)
        client.close()

    assert result == MATCH_DETAILS_FIXTURE


def test_fetch_player_matches_passes_limit(tmp_path):
    with respx.mock:
        route = respx.get("https://api.opendota.com/api/players/123/matches").mock(
            return_value=httpx.Response(200, json=[])
        )
        client = OpenDotaClient(cache_dir=tmp_path)
        client.fetch_player_matches(123, limit=5)
        client.close()

    assert route.calls.last.request.url.params["limit"] == "5"
