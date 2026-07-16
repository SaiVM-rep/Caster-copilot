# src/caster_copilot/index/chunk.py
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
TARGET_MAX_WORDS = 500


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    entity: str
    section: str
    patch_version: str | None = None
    url: str | None = None


def _split_sections(wikitext: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(wikitext))
    if not matches:
        return [("Introduction", wikitext.strip())]

    sections: list[tuple[str, str]] = []
    intro = wikitext[: matches[0].start()].strip()
    if intro:
        sections.append(("Introduction", intro))

    for i, m in enumerate(matches):
        heading = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(wikitext)
        body = wikitext[start:end].strip()
        if body:
            sections.append((heading, body))
    return sections


def _windows_by_sentence(text: str, max_words: int) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    windows: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_words + sentence_words > max_words and current:
            windows.append(" ".join(current))
            current, current_words = [], 0
        current.append(sentence)
        current_words += sentence_words

    if current:
        windows.append(" ".join(current))
    return windows


def chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "entity": chunk.entity,
        "section": chunk.section,
        "patch_version": chunk.patch_version,
        "url": chunk.url,
    }


def chunk_wikitext(
    wikitext: str,
    source: str,
    entity: str,
    patch_version: str | None = None,
    url: str | None = None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section_idx, (heading, body) in enumerate(_split_sections(wikitext)):
        windows = _windows_by_sentence(body, TARGET_MAX_WORDS)
        for window_idx, window_text in enumerate(windows):
            chunk_id = f"{source}:{entity}:{section_idx}:{window_idx}"
            text = window_text if heading == "Introduction" else f"{heading}\n{window_text}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    source=source,
                    entity=entity,
                    section=heading,
                    patch_version=patch_version,
                    url=url,
                )
            )
    return chunks
