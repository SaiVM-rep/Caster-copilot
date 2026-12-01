"""Round-2 fixes: hero names in patch notes, page-aware retrieval, calibrated lexical
scores, hero ban counts, Liquipedia URLs, list formatting, patch label in context."""

import sqlite3

import httpx
import respx

from caster_copilot.generate import _strip_uncited_sentences, build_context_block
from caster_copilot.index import stats_db
from caster_copilot.index.chunk import Chunk, chunk_wikitext
from caster_copilot.ingest.html_text import html_to_text
from caster_copilot.ingest.liquipedia import LiquipediaClient, page_url
from caster_copilot.retrieve import stats_path
from caster_copilot.retrieve.hybrid import BM25Index, hybrid_search, mentioned_pages

PATCH_HTML = """
<div id="toc">Contents 1 Hero Changes</div>
<div class="mw-heading mw-heading2"><h2 id="Hero_Changes">Hero Changes</h2>
<span class="mw-editsection">[<a>edit</a>]</span></div>
<div style="font-size:12pt;display:inline;"><b><a href="/dota2/Pudge" title="Pudge">Pudge</a></b></div>
<ul><li><img alt=""/> Meat Hook damage reduced from 150 to 140.</li></ul>
<div style="font-size:12pt;display:inline;"><b><a href="/dota2/Invoker" title="Invoker">Invoker</a></b></div>
<ul><li>Quas max level increased from 7 to 8.<sup class="reference">[1]</sup></li></ul>
<table><tr><th>Place</th><th>Team</th></tr><tr><td>1st</td><td>Team Falcons</td></tr></table>
"""


# --- HTML -> sectioned text ------------------------------------------------------


def test_html_to_text_keeps_hero_names_as_sections():
    text = html_to_text(PATCH_HTML)
    assert "=== Pudge ===" in text and "=== Invoker ===" in text
    assert "edit" not in text and "Contents" not in text and "[1]" not in text
    chunks = chunk_wikitext(text, source="patch_notes", entity="patch_7.41", patch_version="7.41")
    by_section = {c.section: c.text for c in chunks}
    assert "Meat Hook damage reduced" in by_section["Pudge"]
    assert "Quas max level" in by_section["Invoker"]


def test_html_to_text_keeps_table_rows():
    assert "1st | Team Falcons" in html_to_text(PATCH_HTML)


def test_fetch_rendered_text_uses_parse_api(tmp_path):
    with respx.mock:
        route = respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json={"parse": {"text": {"*": PATCH_HTML}}})
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="test")
        text = client.fetch_patch_text("7.41")
        client.close()
    assert "=== Pudge ===" in text
    params = route.calls.last.request.url.params
    assert params["action"] == "parse" and params["page"] == "7.41" and params["redirects"] == "1"


def test_page_url_for_attribution():
    assert page_url("Team Spirit") == "https://liquipedia.net/dota2/Team_Spirit"
    assert page_url("Version_7.41") == "https://liquipedia.net/dota2/Version_7.41"


# --- Page-aware retrieval ---------------------------------------------------------


def _c(cid, entity, text, patch=None):
    return Chunk(chunk_id=cid, text=text, source="liquipedia", entity=entity, section="s",
                 patch_version=patch, url=None)


CORPUS = [
    _c("ti25", "The_International/2025", "Grand final: Team Falcons defeated Xtreme Gaming 3-2."),
    _c("ti24", "The_International/2024", "The International grand final was won by Team Liquid."),
    _c("col", "Collapse", "Collapse is an offlaner famous for his Magnus Reverse Polarity plays."),
    _c("sp", "Team_Spirit", "Team Spirit won The International twice."),
    _c("crit", "Cr1t-", "Cr1t- is a support player."),
]


def test_mentioned_pages_understands_tournament_and_team_shorthands():
    idx = BM25Index.build(CORPUS)
    assert mentioned_pages("Who won TI 2025?", idx) == {"The_International/2025"}
    assert mentioned_pages("Who won The International 2025?", idx) == {"The_International/2025"}
    assert mentioned_pages("How is Spirit doing?", idx) == {"Team_Spirit"}
    assert mentioned_pages("What does Cr1t play?", idx) == {"Cr1t-"}
    assert mentioned_pages("Who won the last major?", idx) == set()


class _Embedder:
    def embed_query(self, text):
        return [0.0]


class _DenseFavoursWrongPage:
    def query(self, vector, top_k=5, patch_version=None):
        return [{"score": 0.8, "chunk_id": "ti24", "text": CORPUS[1].text, "source": "liquipedia",
                 "entity": "The_International/2024", "section": "s", "patch_version": None,
                 "url": None}]


def test_named_page_outranks_generic_match():
    hits = hybrid_search("Who won The International 2025?", _Embedder(), _DenseFavoursWrongPage(),
                         BM25Index.build(CORPUS))
    assert hits[0]["chunk_id"] == "ti25"


class _NoDense:
    def query(self, vector, top_k=5, patch_version=None):
        return []


def test_lexical_only_scores_are_on_zero_to_one_scale():
    hits = hybrid_search("Team Spirit International", _Embedder(), _NoDense(), BM25Index.build(CORPUS))
    assert hits and all(0.0 <= h["score"] <= 1.0 for h in hits)


def test_dense_hit_keeps_raw_cosine_score():
    hits = hybrid_search("anything", _Embedder(), _DenseFavoursWrongPage(), BM25Index.build(CORPUS))
    assert next(h for h in hits if h["chunk_id"] == "ti24")["score"] == 0.8


# --- Hero ban counts ----------------------------------------------------------------


def test_hero_card_includes_picks_and_bans():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, [{"id": 14, "localized_name": "Pudge", "pro_pick": 50,
                                     "pro_win": 25, "pro_ban": 120}])
    card = stats_db.hero_win_rate_card(conn, "Pudge")
    assert (card["pro_picks"], card["pro_bans"], card["pick_rate"]) == (50, 120, 50)
    facts = stats_path.answer_stats_query({"hero": ["Pudge"]}, conn)["answer_facts"]
    assert "win rate: 50.0% across 50 recent pro games" in facts[0]
    assert "small sample" not in facts[0]
    # 50 picks total across heroes -> ~5 matches: pick 50/5, ban 120/5 (single-hero fixture)
    assert "ban rate" in facts[1] and "(120 bans)" in facts[1]


def test_tiny_sample_win_rate_is_flagged():
    conn = stats_db.get_connection(":memory:")
    stats_db.load_hero_stats(conn, [
        {"id": 14, "localized_name": "Pudge", "pro_pick": 1, "pro_win": 1, "pro_ban": 0},
        {"id": 74, "localized_name": "Invoker", "pro_pick": 999, "pro_win": 470, "pro_ban": 300},
    ])
    facts = stats_path.answer_stats_query({"hero": ["Pudge"]}, conn)["answer_facts"]
    assert "100.0% across 1 recent pro games" in facts[0] and "small sample" in facts[0]
    assert "~100 recent pro matches" in facts[1] and "ban rate 0.0%" in facts[1]


def test_old_database_without_ban_column_is_migrated(tmp_path):
    db = tmp_path / "old.sqlite"
    old = sqlite3.connect(db)
    old.executescript("""CREATE TABLE hero_patch_stats (hero_id INTEGER NOT NULL, patch TEXT NOT NULL,
        win_rate REAL NOT NULL, pick_rate REAL NOT NULL, as_of TEXT NOT NULL,
        PRIMARY KEY (hero_id, patch));
        INSERT INTO hero_patch_stats VALUES (1, 'current', 0.5, 10, '2026-01-01');""")
    old.commit()
    old.close()
    conn = stats_db.get_connection(db)
    conn.execute("INSERT INTO heroes VALUES (1, 'Axe')")
    card = stats_db.hero_win_rate_card(conn, "Axe")
    assert card["pro_bans"] == 0 and card["win_rate"] == 0.5


# --- Non-answers, team results ---------------------------------------------------------


class _Gen:
    def __init__(self, text):
        self.text = text

    def generate_text(self, prompt):
        return self.text


_CTX = [{"source": "liquipedia", "text": "EWC 2025 was held in Riyadh."}]


def test_cited_not_covered_sentence_is_a_refusal():
    from caster_copilot.generate import generate_answer

    r = generate_answer("Who won EWC 2025?", _CTX,
                        _Gen("The provided context does not cover who won the Esports World Cup 2025 [1]."))
    assert r.grounded is False


def test_real_fact_plus_caveat_is_still_an_answer():
    from caster_copilot.generate import generate_answer

    r = generate_answer("Who won EWC 2025?", _CTX, _Gen(
        "EWC 2025 was held in Riyadh [1]. The context does not mention the winner [1]."))
    assert r.grounded is True


def _team_conn():
    conn = stats_db.get_connection(":memory:")
    for tid, name, opp in [(1, "Team Spirit", "OG"), (2, "Team Falcons", "Team Liquid")]:
        stats_db.load_team_matches(conn, tid, name, [
            {"match_id": tid * 100 + i, "start_time": 1000 + i, "radiant": True,
             "radiant_win": i % 2 == 0, "opposing_team_name": opp} for i in range(8)
        ])
    return conn


def test_team_results_readable_and_honour_last_n():
    facts = stats_path.answer_stats_query({"team": ["Team Spirit"]}, _team_conn(), last_n=3)["answer_facts"]
    assert facts == ["Team Spirit last 3 results (most recent first): L vs OG, W vs OG, L vs OG "
                     "— record 1-2"]


def test_versus_question_returns_both_teams():
    facts = stats_path.answer_stats_query({"team": ["Team Spirit", "Team Falcons"]}, _team_conn())["answer_facts"]
    assert len(facts) == 2 and facts[1].startswith("Team Falcons last 8 results")


def test_last_n_from_query():
    assert stats_path.last_n_from_query("Spirit's last 5 results") == 5
    assert stats_path.last_n_from_query("last 500 games") == 50
    assert stats_path.last_n_from_query("Spirit's recent results") is None


# --- Formatting & context -----------------------------------------------------------


def test_list_answers_keep_their_lines():
    raw = "Changes in 7.42:\n- Pudge hook damage reduced [1]\n- Invoker Quas buffed [2]\n- Uncited claim"
    assert _strip_uncited_sentences(raw) == "- Pudge hook damage reduced [1]\n- Invoker Quas buffed [2]"


def test_citation_on_its_own_line_stays_with_its_sentence():
    assert _strip_uncited_sentences("Spirit won TI.\n[1]") == "Spirit won TI. [1]"


def test_single_line_answers_unchanged():
    raw = "Invoker's win rate is 60%. [1] I think he is fun."
    assert _strip_uncited_sentences(raw) == "Invoker's win rate is 60%. [1]"


def test_context_labels_patch_version():
    ctx, _ = build_context_block([{"source": "patch_notes", "patch_version": "7.41", "text": "x"},
                                  {"source": "liquipedia", "text": "y"}])
    assert "[1] (patch_notes, patch 7.41) x" in ctx
    assert "[2] (liquipedia) y" in ctx
