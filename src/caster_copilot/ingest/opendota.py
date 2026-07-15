from pathlib import Path
from typing import Any

from caster_copilot.ingest.http_client import CachedClient

OPENDOTA_RATE_LIMIT_SECONDS = 1.0  # 60 req/min


class OpenDotaClient:
    def __init__(
        self,
        cache_dir: Path,
        base_url: str = "https://api.opendota.com/api",
    ) -> None:
        self._client = CachedClient(
            base_url=base_url,
            cache_dir=cache_dir,
            min_interval_seconds=OPENDOTA_RATE_LIMIT_SECONDS,
        )

    def fetch_hero_stats(self) -> list[dict[str, Any]]:
        return self._client.get_json("/heroStats")

    def fetch_team_matches(self, team_id: int) -> list[dict[str, Any]]:
        return self._client.get_json(f"/teams/{team_id}/matches")

    def fetch_player_matches(self, account_id: int, limit: int = 10) -> list[dict[str, Any]]:
        return self._client.get_json(
            f"/players/{account_id}/matches", params={"limit": limit}
        )

    def fetch_match_details(self, match_id: int) -> dict[str, Any]:
        return self._client.get_json(f"/matches/{match_id}")

    def close(self) -> None:
        self._client.close()
