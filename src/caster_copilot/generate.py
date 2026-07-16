import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

CITATION_RE = re.compile(r"\[(\d+)\]")
REFUSAL_MESSAGE = "I can't ground that right now."

SYSTEM_PROMPT = """You are Caster Copilot, a live-broadcast assistant.
Answer ONLY using the numbered context below. Every sentence with a factual
claim MUST end with a citation like [1]. If the context does not contain
enough information to answer, respond exactly with: NOT_GROUNDED

Context:
{context}

Question: {query}
Answer:"""


class LLMClientProtocol(Protocol):
    def generate_text(self, prompt: str) -> str: ...


@dataclass
class GroundedAnswer:
    answer: str
    citations: list[dict[str, Any]]
    grounded: bool


def _refusal() -> GroundedAnswer:
    return GroundedAnswer(answer=REFUSAL_MESSAGE, citations=[], grounded=False)


def build_context_block(items: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    lines = []
    citations = []
    for i, item in enumerate(items, start=1):
        lines.append(f"[{i}] ({item.get('source')}) {item.get('text', '')}")
        citations.append({"id": i, **item})
    return "\n".join(lines), citations


_LEADING_CITATION_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")


def _strip_uncited_sentences(answer: str) -> str:
    # Naive sentence splitting puts a citation like "[1]" that trails a
    # sentence at the start of the *next* chunk instead. Re-attach any
    # leading citation to the previous sentence before filtering.
    parts = re.split(r"(?<=[.!?])\s+", answer)
    sentences: list[str] = []
    for part in parts:
        m = _LEADING_CITATION_RE.match(part)
        if m and sentences:
            sentences[-1] += f" [{m.group(1)}]"
            remainder = m.group(2)
            if remainder:
                sentences.append(remainder)
        else:
            sentences.append(part)
    kept = [s for s in sentences if CITATION_RE.search(s)]
    return " ".join(kept)


def generate_answer(
    query: str, retrieved_items: list[dict[str, Any]], client: LLMClientProtocol
) -> GroundedAnswer:
    if not retrieved_items:
        return _refusal()

    context, citations = build_context_block(retrieved_items)
    raw = client.generate_text(SYSTEM_PROMPT.format(context=context, query=query))

    if raw.strip() == "NOT_GROUNDED":
        return _refusal()

    cleaned = _strip_uncited_sentences(raw)
    if not cleaned.strip():
        return _refusal()

    used_ids = {int(m) for m in CITATION_RE.findall(cleaned)}
    used_citations = [c for c in citations if c["id"] in used_ids]
    return GroundedAnswer(answer=cleaned, citations=used_citations, grounded=True)


class GeminiClient:
    """Real adapter used at runtime. Implements LLMClientProtocol (generate.py)
    and GeminiClientProtocol (router.py) via duck typing."""

    def __init__(self, api_key: str, model_name: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name

    def generate_text(self, prompt: str) -> str:
        response = self._client.models.generate_content(model=self._model_name, contents=prompt)
        return response.text or ""

    def generate_json(self, prompt: str) -> dict[str, Any]:
        text = self.generate_text(prompt).strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)
