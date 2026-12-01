import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from caster_copilot.generate import LLMUnavailableError

Route = Literal["stats", "text", "patch", "mixed"]

# Keyword families. Keep them specific: a generic word (e.g. bare "patch" or "team")
# would flip existing single-route questions into "mixed". Bare "patch" is deliberately
# absent so "win rate in the current patch" stays a pure stats question.
STAT_KEYWORDS = re.compile(
    r"\b("
    r"win ?rates?|win %|win percentage|last \d+|record|gpm|xpm|kda|kills|deaths|assists"
    r"|pick ?rates?|ban ?rates?|picking|picked|picks|banned|bans|stats?|statistics"
    r"|how many|average|avg|wins|losses|results|matches played|games played|most played"
    r"|performance|net ?worth|last hits|win(ning)? streak|head to head|h2h|vs|versus|scoreline"
    r")\b",
    re.IGNORECASE,
)
PATCH_KEYWORDS = re.compile(
    r"\b("
    r"latest patch|new patch|patch notes|patch changes|changed|changes|change ?log"
    r"|nerf(s|ed)?|buff(s|ed)?|rework(s|ed)?|updated?|version \d|7\.\d{2}[a-z]?"
    r")\b",
    re.IGNORECASE,
)
TEXT_KEYWORDS = re.compile(
    r"\b("
    r"roster|line-?up|who is|who are|who was|who's|known for|history|formed|founded|form"
    r"|transfers?|which team|plays? for|played for|playing for|joined|left|signed|benched"
    r"|stand-?in|retired|coach(ed)?|captain|position|role|real name|nationality|country"
    r"|born|age|achievements?|titles?|trophies|won|champions?|championship|placed"
    r"|placement|finished|prize pool|prize|earnings|tournaments?|major|the international"
    r"|ti ?\d{0,4}|biography|bio|career|background|tell me|about|describe|explain"
    r"|what happened|members|players?"
    r")\b",
    re.IGNORECASE,
)

# Short names casters actually say. Generated aliases strip "Team " / " Esports" /
# " Gaming" / " Team"; ambiguous Dota words are excluded ("vision" = wards).
_TEAM_EXTRA_ALIASES = {"Gaimin Gladiators": ["GG", "Gaimin"], "Xtreme Gaming": ["XG"]}
_ALIAS_DENYLIST = {"vision", "team"}


def _team_aliases(name: str) -> list[str]:
    aliases = [name]
    short = re.sub(r"^Team\s+", "", name)
    short = re.sub(r"\s+(Esports|Gaming|Team)$", "", short)
    if short != name and short.lower() not in _ALIAS_DENYLIST and len(short) >= 3:
        aliases.append(short)
    aliases.extend(_TEAM_EXTRA_ALIASES.get(name, []))
    return aliases


@dataclass
class KnownEntities:
    heroes: list[str] = field(default_factory=list)
    teams: list[str] = field(default_factory=list)
    players: list[str] = field(default_factory=list)


@dataclass
class RouteDecision:
    route: Route
    entities: dict[str, list[str]] = field(
        default_factory=lambda: {"hero": [], "team": [], "player": []}
    )
    confidence: float = 1.0
    via: Literal["rules", "llm", "fallback"] = "rules"


class GeminiClientProtocol(Protocol):
    def generate_json(self, prompt: str) -> dict[str, Any]: ...


def _match_names(query: str, names: list[str]) -> list[str]:
    lowered = query.lower()
    return [
        name
        for name in names
        if re.search(rf"\b{re.escape(name.lower())}\b", lowered)
    ]


def _match_teams(query: str, teams: list[str]) -> list[str]:
    """Canonical team names mentioned in the query, by full name or alias."""
    return [team for team in teams if _match_names(query, _team_aliases(team))]


def _extract_entities(query: str, known: KnownEntities) -> dict[str, list[str]]:
    return {
        "hero": _match_names(query, known.heroes),
        "team": _match_teams(query, known.teams),
        "player": _match_names(query, known.players),
    }


def classify_by_rules(query: str, known: KnownEntities) -> RouteDecision | None:
    has_stat = bool(STAT_KEYWORDS.search(query))
    has_patch = bool(PATCH_KEYWORDS.search(query))
    has_text = bool(TEXT_KEYWORDS.search(query))
    entities = _extract_entities(query, known)

    signal_count = sum([has_stat, has_patch, has_text])
    if signal_count == 0:
        return None
    if signal_count > 1:
        return RouteDecision(route="mixed", entities=entities, confidence=0.7, via="rules")
    if has_stat:
        return RouteDecision(route="stats", entities=entities, confidence=0.9, via="rules")
    if has_patch:
        return RouteDecision(route="patch", entities=entities, confidence=0.9, via="rules")
    return RouteDecision(route="text", entities=entities, confidence=0.9, via="rules")


LLM_ROUTE_PROMPT = """Classify the caster's question into exactly one JSON object of the form:
{{"route": "stats"|"text"|"patch"|"mixed", "entities": {{"hero": [...], "team": [...], "player": [...]}}}}

Question: {query}
Return only the JSON object, no prose."""


def classify_by_llm(query: str, client: GeminiClientProtocol) -> RouteDecision:
    raw = client.generate_json(LLM_ROUTE_PROMPT.format(query=query))
    return RouteDecision(
        route=raw["route"],
        entities=raw.get("entities", {"hero": [], "team": [], "player": []}),
        confidence=0.6,
        via="llm",
    )


def classify(query: str, known: KnownEntities, client: GeminiClientProtocol | None) -> RouteDecision:
    decision = classify_by_rules(query, known)
    if decision is not None:
        return decision
    try:
        return classify_by_llm(query, client)
    except (LLMUnavailableError, ValueError, KeyError):
        # LLM down or returned malformed JSON: route to text retrieval, which
        # needs no LLM to search. Generation may still refuse if nothing grounds.
        return RouteDecision(
            route="text", entities=_extract_entities(query, known), confidence=0.3, via="fallback"
        )
