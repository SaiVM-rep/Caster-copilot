import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Route = Literal["stats", "text", "patch", "mixed"]

STAT_KEYWORDS = re.compile(
    r"\b(win rate|last \d+|record|gpm|pick rate|picking|picked|stats?)\b", re.IGNORECASE
)
PATCH_KEYWORDS = re.compile(
    r"\b(latest patch|new patch|patch notes|changed|nerf(ed)?|buff(ed)?)\b", re.IGNORECASE
)
TEXT_KEYWORDS = re.compile(
    r"\b(roster|who is|known for|history|formed|form\b|transfer|which team|plays? for)\b",
    re.IGNORECASE,
)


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
    via: Literal["rules", "llm"] = "rules"


class GeminiClientProtocol(Protocol):
    def generate_json(self, prompt: str) -> dict[str, Any]: ...


def _match_names(query: str, names: list[str]) -> list[str]:
    lowered = query.lower()
    return [name for name in names if name.lower() in lowered]


def _extract_entities(query: str, known: KnownEntities) -> dict[str, list[str]]:
    return {
        "hero": _match_names(query, known.heroes),
        "team": _match_names(query, known.teams),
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
    return classify_by_llm(query, client)
