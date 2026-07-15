from pathlib import Path

from caster_copilot import config
from caster_copilot.ingest.http_client import CachedClient

LIQUIPEDIA_RATE_LIMIT_SECONDS = 2.0  # 1 req / 2s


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

    def fetch_page_wikitext(self, title: str) -> str:
        data = self._client.get_json(
            self._api_path,
            params={
                "action": "query",
                "prop": "revisions",
                "titles": title,
                "rvprop": "content",
                "format": "json",
            },
        )
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        return page["revisions"][0]["*"]

    def fetch_patch_page(self, patch_version: str) -> str:
        return self.fetch_page_wikitext(f"Patch_{patch_version}")

    def close(self) -> None:
        self._client.close()
