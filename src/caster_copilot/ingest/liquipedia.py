from pathlib import Path

from caster_copilot import config
from caster_copilot.ingest.http_client import CachedClient

LIQUIPEDIA_RATE_LIMIT_SECONDS = 2.0  # 1 req / 2s
LIQUIPEDIA_PARSE_RATE_LIMIT_SECONDS = 30.0  # action=parse: 1 req / 30s (Liquipedia API terms)


def page_url(title: str, base_url: str = config.LIQUIPEDIA_BASE_URL) -> str:
    """Public page URL, required for CC-BY-SA attribution on every Liquipedia citation."""
    return f"{base_url}/dota2/{title.strip().replace(' ', '_')}"


class PageNotFoundError(Exception):
    """Raised when a Liquipedia page title does not exist."""


class LiquipediaClient:
    def __init__(
        self,
        cache_dir: Path,
        user_agent: str,
        base_url: str = config.LIQUIPEDIA_BASE_URL,
        api_path: str = config.LIQUIPEDIA_API_PATH,
    ) -> None:
        self._api_path = api_path
        self._client = CachedClient(
            base_url=base_url,
            cache_dir=cache_dir,
            min_interval_seconds=LIQUIPEDIA_RATE_LIMIT_SECONDS,
            headers={"User-Agent": user_agent},
        )
        # Separate client so action=parse gets its own, stricter pacing.
        self._parse_client = CachedClient(
            base_url=base_url,
            cache_dir=cache_dir,
            min_interval_seconds=LIQUIPEDIA_PARSE_RATE_LIMIT_SECONDS,
            headers={"User-Agent": user_agent},
        )

    def fetch_page_html(self, title: str) -> str:
        """Fully rendered page HTML (action=parse). Rate-limited to 1 req / 30s."""
        data = self._parse_client.get_json(
            self._api_path,
            params={"action": "parse", "page": title, "prop": "text", "format": "json",
                    "redirects": "1"},
        )
        if "error" in data or "parse" not in data:
            raise PageNotFoundError(title)
        return data["parse"]["text"]["*"]

    def fetch_rendered_text(self, title: str) -> str:
        """Rendered page as sectioned text, keeping what plain-text extracts drop:
        hero/item names on patch pages, standings/prize tables on tournament pages
        (see ingest/html_text.py). Slow: 1 req / 30s."""
        from caster_copilot.ingest.html_text import html_to_text

        text = html_to_text(self.fetch_page_html(title))
        if not text.strip():
            raise PageNotFoundError(title)
        return text

    def fetch_patch_text(self, patch_version: str) -> str:
        return self.fetch_rendered_text(patch_version)

    def fetch_page_wikitext(self, title: str) -> str:
        data = self._client.get_json(
            self._api_path,
            params={
                "action": "query",
                "prop": "revisions",
                "titles": title,
                "rvprop": "content",
                "format": "json",
                # Follow redirects (e.g. "7.37" -> "Version 7.37"); without this the
                # stored text is just "#REDIRECT [[...]]".
                "redirects": "1",
            },
        )
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        if "missing" in page or "revisions" not in page:
            raise PageNotFoundError(title)
        return page["revisions"][0]["*"]

    def fetch_page_text(self, title: str) -> str:
        """Rendered page as plain text (TextExtracts), with templates expanded.
        Liquipedia pages are template-heavy: raw wikitext often holds only
        placeholders like {{ChangelogList|...}}, while this returns the actual
        content readers see. Headings come back as "== Section ==" lines."""
        data = self._client.get_json(
            self._api_path,
            params={
                "action": "query",
                "prop": "extracts",
                "titles": title,
                "explaintext": "1",
                "format": "json",
                "redirects": "1",
            },
        )
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        text = page.get("extract")
        if "missing" in page or not text or not text.strip():
            raise PageNotFoundError(title)
        return text

    def fetch_patch_page(self, patch_version: str) -> str:
        # Liquipedia patch pages are titled by the bare version (e.g. "7.37"),
        # not "Patch_7.37".
        return self.fetch_page_wikitext(patch_version)

    def close(self) -> None:
        self._client.close()
        self._parse_client.close()
