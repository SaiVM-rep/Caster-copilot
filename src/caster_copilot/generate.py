import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

CITATION_RE = re.compile(r"\[(\d+)\]")
REFUSAL_MESSAGE = "I can't ground that right now."

SYSTEM_PROMPT = """You are Caster Copilot, a live-broadcast assistant.
Answer ONLY using the numbered context below. Every sentence with a factual
claim MUST end with a citation like [1]. Copy numbers exactly; never add facts
that are not in the context.
If the context holds facts relevant to the question, answer with them even when
they only partly answer it: e.g. list the exact changes instead of judging
"buff" or "nerf", and briefly say what the context does not cover. If a stat
comes from a small sample, say so.
Only if nothing in the context is relevant to the question, respond exactly
with: NOT_GROUNDED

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
        label = item.get("source")
        if item.get("patch_version"):
            label = f"{label}, patch {item['patch_version']}"  # so the model knows which patch
        lines.append(f"[{i}] ({label}) {item.get('text', '')}")
        citations.append({"id": i, **item})
    return "\n".join(lines), citations


_LEADING_CITATION_RE = re.compile(r"^((?:\[\d+\]\s*)+)(.*)$")
# Multi-citations the model sometimes emits: "[1, 3]", "[1,3]", "[1; 3]", "[1-3]".
_MULTI_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)+)\]")


def _normalize_citations(answer: str) -> str:
    """Rewrite "[1, 3]" as "[1][3]" (and "[1-3]" as "[1][2][3]") so per-sentence
    citation checks recognise them instead of stripping the sentence."""

    def expand(m: re.Match[str]) -> str:
        ids: list[int] = []
        for part in re.split(r"\s*[,;]\s*", m.group(1)):
            bounds = re.split(r"\s*[–-]\s*", part)
            if len(bounds) == 2 and int(bounds[1]) >= int(bounds[0]) and int(bounds[1]) - int(bounds[0]) < 20:
                ids.extend(range(int(bounds[0]), int(bounds[1]) + 1))
            else:
                ids.extend(int(b) for b in bounds)
        return "".join(f"[{i}]" for i in ids)

    return _MULTI_CITATION_RE.sub(expand, answer)


def _strip_uncited_sentences(answer: str) -> str:
    """Drop uncited sentences, line by line, so list/paragraph structure survives."""
    # A line holding only citations belongs to the line above it.
    answer = re.sub(r"\n[ \t]*((?:\[\d+\][ \t]*)+)(?=\n|$)", r" \1", answer)
    kept_lines = [_strip_uncited_in_line(line) for line in answer.splitlines()]
    return "\n".join(line for line in kept_lines if line.strip())


def _strip_uncited_in_line(answer: str) -> str:
    # Naive sentence splitting puts a citation like "[1]" that trails a
    # sentence at the start of the *next* chunk instead. Re-attach any
    # leading citation to the previous sentence before filtering.
    parts = re.split(r"(?<=[.!?])\s+", answer)
    sentences: list[str] = []
    for part in parts:
        m = _LEADING_CITATION_RE.match(part)
        if m and sentences:
            sentences[-1] += " " + m.group(1).replace(" ", "")
            remainder = m.group(2)
            if remainder:
                sentences.append(remainder)
        else:
            sentences.append(part)
    kept = [s for s in sentences if CITATION_RE.search(s)]
    return " ".join(kept)


# "The provided context does not cover who won X [1]." — a refusal dressed as an answer.
_NON_ANSWER_RE = re.compile(
    r"\b(context|sources?|information|passages?)\b[^.]*?"
    r"\b(does not|doesn't|do not|don't|did not|no)\b[^.]*?"
    r"\b(cover|contain|mention|include|say|specify|state|provide|information|details?)\b"
    r"|\bnot (covered|mentioned|specified|provided|available|included)\b",
    re.IGNORECASE,
)


def _is_non_answer(answer: str) -> bool:
    """True when every sentence only says the sources lack the answer."""
    sentences = [
        CITATION_RE.sub("", s).strip()
        for s in re.split(r"(?<=[.!?])\s+|\n", answer)
    ]
    sentences = [s for s in sentences if s.strip(" -*•.")]
    return bool(sentences) and all(_NON_ANSWER_RE.search(s) for s in sentences)


def generate_answer(
    query: str, retrieved_items: list[dict[str, Any]], client: LLMClientProtocol
) -> GroundedAnswer:
    if not retrieved_items:
        return _refusal()

    context, citations = build_context_block(retrieved_items)
    raw = client.generate_text(SYSTEM_PROMPT.format(context=context, query=query))

    if raw.strip() == "NOT_GROUNDED":
        return _refusal()

    cleaned = _strip_uncited_sentences(_normalize_citations(raw))
    if not cleaned.strip() or _is_non_answer(cleaned):
        return _refusal()

    used_ids = {int(m) for m in CITATION_RE.findall(cleaned)}
    used_citations = [c for c in citations if c["id"] in used_ids]
    return GroundedAnswer(answer=cleaned, citations=used_citations, grounded=True)


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s")


def _clip(text: str, max_chars: int) -> str:
    """Shorten text to at most max_chars, preferring a sentence boundary."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(cut)]
    if ends and ends[-1] > max_chars // 3:
        return cut[: ends[-1]].strip()
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"


def extractive_answer(
    retrieved_items: list[dict[str, Any]], max_items: int = 3, max_chars: int = 320
) -> GroundedAnswer:
    """No-LLM answer: quote the top retrieved items verbatim, each cited.
    Grounded by construction — nothing is generated."""
    if not retrieved_items:
        return _refusal()
    top = sorted(retrieved_items, key=lambda r: r.get("score", 0.0), reverse=True)[:max_items]
    _, citations = build_context_block(top)
    lines = [f"{_clip(str(item.get('text', '')), max_chars)} [{i}]" for i, item in enumerate(top, 1)]
    return GroundedAnswer(answer="\n\n".join(lines), citations=citations, grounded=True)


class LLMUnavailableError(RuntimeError):
    """The LLM provider is temporarily unavailable (overloaded / rate-limited)
    and retries were exhausted. Callers may degrade gracefully."""


# HTTP codes Gemini returns for temporary conditions worth retrying.
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class GeminiClient:
    """Real adapter used at runtime. Implements LLMClientProtocol (generate.py)
    and GeminiClientProtocol (router.py) via duck typing."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
        timeout_seconds: float = 20.0,
        sleep: Callable[[float], None] = time.sleep,
        client: Any = None,
        fallback_models: Sequence[str] = (),
    ) -> None:
        if client is None:
            from google import genai
            from google.genai import types

            # Without a timeout an overloaded Gemini can hang a request for minutes.
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            )
        self._client = client
        self._model_name = model_name
        self._models = [model_name, *[m for m in fallback_models if m and m != model_name]]
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep
        self.last_model: str | None = None  # model that produced the most recent response

    def generate_text(self, prompt: str) -> str:
        """Try the primary model, then each backup model, each with retries on
        transient errors. Raises LLMUnavailableError only if every model fails."""
        last_error: LLMUnavailableError | None = None
        for model in self._models:
            try:
                text = self._generate_with_retries(model, prompt)
                self.last_model = model
                return text
            except LLMUnavailableError as exc:
                last_error = exc
        assert last_error is not None
        raise last_error

    def _generate_with_retries(self, model: str, prompt: str) -> str:
        import httpx
        from google.genai import errors as genai_errors

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.generate_content(model=model, contents=prompt)
                return response.text or ""
            except (genai_errors.APIError, httpx.TransportError) as exc:
                if isinstance(exc, genai_errors.APIError) and exc.code not in TRANSIENT_STATUS_CODES:
                    raise  # permanent (bad key, unknown model, ...): surface as before
                if attempt == self._max_retries:
                    raise LLMUnavailableError(
                        f"{model} unavailable after {attempt + 1} attempts: {exc!r}"
                    ) from exc
                self._sleep(self._backoff_seconds * (2**attempt))
        raise AssertionError("unreachable")

    def generate_json(self, prompt: str) -> dict[str, Any]:
        text = self.generate_text(prompt).strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)
