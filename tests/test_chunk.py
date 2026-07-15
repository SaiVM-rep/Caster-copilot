# tests/test_chunk.py
from caster_copilot.index.chunk import chunk_wikitext

SAMPLE_WIKITEXT = (
    "{{Infobox team}}\nShort intro paragraph about the team.\n\n"
    "== Roster ==\n"
    + ("The roster has five active players competing internationally. " * 100)
    + "\n\n== History ==\nThe team formed in 2018 and has since won several titles."
)


def test_chunks_are_tagged_with_metadata():
    chunks = chunk_wikitext(
        SAMPLE_WIKITEXT, source="liquipedia", entity="Team_Spirit", url="https://liquipedia.net/dota2/Team_Spirit"
    )

    assert len(chunks) >= 2
    for c in chunks:
        assert c.source == "liquipedia"
        assert c.entity == "Team_Spirit"
        assert c.url == "https://liquipedia.net/dota2/Team_Spirit"
        assert c.chunk_id


def test_sections_are_split_on_headings():
    chunks = chunk_wikitext(SAMPLE_WIKITEXT, source="liquipedia", entity="Team_Spirit")
    sections = {c.section for c in chunks}

    assert "Introduction" in sections
    assert "Roster" in sections
    assert "History" in sections


def test_long_section_is_split_into_multiple_windows_without_mid_sentence_breaks():
    chunks = chunk_wikitext(SAMPLE_WIKITEXT, source="liquipedia", entity="Team_Spirit")
    roster_chunks = [c for c in chunks if c.section == "Roster"]

    assert len(roster_chunks) >= 2
    for c in roster_chunks:
        stripped = c.text.strip()
        assert stripped.endswith((".", "!", "?"))
        word_count = len(stripped.split())
        assert word_count <= 520


def test_patch_version_and_source_tagged_on_patch_chunks():
    patch_text = "== Hero Updates ==\nHero X now deals more damage."
    chunks = chunk_wikitext(patch_text, source="patch_notes", entity="patch_7.38", patch_version="7.38")

    assert all(c.patch_version == "7.38" for c in chunks)
    assert all(c.source == "patch_notes" for c in chunks)
