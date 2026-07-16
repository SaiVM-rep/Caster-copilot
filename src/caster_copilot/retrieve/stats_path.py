from typing import Any

from caster_copilot.index import stats_db


def answer_stats_query(entities: dict[str, list[str]], conn: Any) -> dict[str, Any] | None:
    players = entities.get("player", [])
    heroes = entities.get("hero", [])
    teams = entities.get("team", [])

    if players and heroes:
        card = stats_db.player_hero_gpm_card(conn, players[0], heroes[0])
        if card:
            return {
                "answer_facts": [
                    f"{card['player']} avg GPM on {card['hero']}: {card['avg_gpm']:.0f} "
                    f"(last {card['n_matches']} matches)"
                ],
                "citations": [{"source": card["source"], "as_of": card["as_of"]}],
            }

    for name in heroes:
        card = stats_db.hero_win_rate_card(conn, name)
        if card:
            return {
                "answer_facts": [
                    f"{card['hero']} win rate: {card['win_rate']:.1%} (patch {card['patch']})"
                ],
                "citations": [{"source": card["source"], "as_of": card["as_of"]}],
            }

    for name in teams:
        team = stats_db.team_last_n_results(conn, name)
        if team:
            return {
                "answer_facts": [f"{team['team']} last results: {team['results']}"],
                "citations": [{"source": team["source"], "as_of": team["as_of"]}],
            }

    return None
