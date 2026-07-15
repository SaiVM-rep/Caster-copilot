import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx


class CachedClient:
    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        min_interval_seconds: float = 0.0,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.min_interval_seconds = min_interval_seconds
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call_ts: float = 0.0
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Accept-Encoding": "gzip", **(headers or {})},
            timeout=timeout,
        )

    def _cache_key(self, path: str, params: dict[str, Any]) -> Path:
        raw = json.dumps({"path": path, "params": params}, sort_keys=True)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _respect_rate_limit(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_call_ts
        wait = self.min_interval_seconds - elapsed
        if wait > 0:
            time.sleep(wait)

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        cache_file = self._cache_key(path, params)
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        self._respect_rate_limit()
        response = self._client.get(path, params=params)
        response.raise_for_status()
        self._last_call_ts = time.monotonic()

        data = response.json()
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    def close(self) -> None:
        self._client.close()
