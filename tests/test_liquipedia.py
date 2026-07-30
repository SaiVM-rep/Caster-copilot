import httpx
import respx

from caster_copilot.ingest.liquipedia import LiquipediaClient

WIKITEXT_RESPONSE = {
    "query": {
        "pages": {
            "12345": {
                "pageid": 12345,
                "title": "Team Spirit",
                "revisions": [{"*": "{{Infobox}}\n== Roster ==\nText about the roster."}],
            }
        }
    }
}


def test_fetch_page_wikitext_extracts_content(tmp_path):
    with respx.mock:
        respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=WIKITEXT_RESPONSE)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="CasterCopilot/1.0 (test)")
        text = client.fetch_page_wikitext("Team_Spirit")
        client.close()

    assert text == "{{Infobox}}\n== Roster ==\nText about the roster."


def test_fetch_page_wikitext_sends_user_agent_and_params(tmp_path):
    with respx.mock:
        route = respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=WIKITEXT_RESPONSE)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="CasterCopilot/1.0 (test)")
        client.fetch_page_wikitext("Team_Spirit")
        client.close()

    sent = route.calls.last.request
    assert sent.headers["User-Agent"] == "CasterCopilot/1.0 (test)"
    assert sent.url.params["action"] == "query"
    assert sent.url.params["prop"] == "revisions"
    assert sent.url.params["titles"] == "Team_Spirit"
    assert sent.url.params["rvprop"] == "content"
    assert sent.url.params["format"] == "json"


def test_fetch_patch_page_uses_patch_title(tmp_path):
    with respx.mock:
        route = respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=WIKITEXT_RESPONSE)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="CasterCopilot/1.0 (test)")
        client.fetch_patch_page("7.38")
        client.close()

    assert route.calls.last.request.url.params["titles"] == "7.38"


MISSING_PAGE_RESPONSE = {
    "query": {"pages": {"-1": {"ns": 0, "title": "Nope", "missing": ""}}}
}


def test_fetch_page_wikitext_raises_on_missing_page(tmp_path):
    import pytest

    from caster_copilot.ingest.liquipedia import PageNotFoundError

    with respx.mock:
        respx.get("https://liquipedia.net/dota2/api.php").mock(
            return_value=httpx.Response(200, json=MISSING_PAGE_RESPONSE)
        )
        client = LiquipediaClient(cache_dir=tmp_path, user_agent="CasterCopilot/1.0 (test)")
        with pytest.raises(PageNotFoundError):
            client.fetch_page_wikitext("Nope")
        client.close()
