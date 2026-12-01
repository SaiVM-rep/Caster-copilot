import re
from typing import Any

from caster_copilot.index import stats_db


SMALL_SAMPLE_GAMES = 20


def _hero_facts(card: dict[str, Any], total_matches: int) -> list[str]:
    """Win rate always states its sample size: '100% win rate' from 1 game is not a stat
    to read on air."""
    picks, bans = card["pro_picks"], card["pro_bans"]
    caution = " — small sample, treat with caution" if picks < SMALL_SAMPLE_GAMES else ""
    facts = [
        f"{card['hero']} win rate: {card['win_rate']:.1%} across {picks} recent pro games "
        f"(patch {card['patch']}){caution}"
    ]
    if total_matches:
        facts.append(
            f"{card['hero']} in ~{total_matches} recent pro matches: pick rate "
            f"{picks / total_matches:.1%} ({picks} picks), ban rate {bans / total_matches:.1%} "
            f"({bans} bans)"
        )
    return facts


def answer_stats_query(
    entities: dict[str, list[str]], conn: Any, last_n: int | None = None
) -> dict[str, Any] | None:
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
                "answer_facts": _hero_facts(card, stats_db.estimated_pro_match_count(conn)),
                "citations": [{"source": card["source"], "as_of": card["as_of"]}],
            }

    # Every named team, not just the first ("Spirit vs Falcons" needs both).
    facts, citations = [], []
    for name in teams:
        team = stats_db.team_last_n_results(conn, name, n=last_n or DEFAULT_LAST_N)
        if team:
            facts.append(_team_fact(team))
            citations.append({"source": team["source"], "as_of": team["as_of"]})
    if facts:
        return {"answer_facts": facts, "citations": citations[:1]}

    return None


DEFAULT_LAST_N = 10
MAX_LAST_N = 50


def _team_fact(team: dict[str, Any]) -> str:
    """'Team Spirit last 3 results (most recent first): L vs Team Yandex, W vs Team
    Liquid, W vs OG — record 2-1' — readable on air (was a raw Python list)."""
    results = team["results"]
    wins = sum(r["won"] for r in results)
    games = ", ".join(f"{'W' if r['won'] else 'L'} vs {r['opponent'] or 'unknown'}" for r in results)
    return (
        f"{team['team']} last {len(results)} results (most recent first): {games} "
        f"— record {wins}-{len(results) - wins}"
    )


def last_n_from_query(query: str) -> int | None:
    """'last 5 results' -> 5 (capped), else None."""
    m = re.search(r"\blast (\d{1,3})\b", query, re.IGNORECASE)
    return min(int(m.group(1)), MAX_LAST_N) if m and int(m.group(1)) > 0 else None
