import time

import httpx
import respx

from caster_copilot.ingest.http_client import CachedClient


def test_get_json_caches_response(tmp_path):
    with respx.mock:
        route = respx.get("https://example.test/api/thing").mock(
            return_value=httpx.Response(200, json={"value": 42})
        )
        client = CachedClient(base_url="https://example.test", cache_dir=tmp_path)
        first = client.get_json("/api/thing", params={"id": 1})
        second = client.get_json("/api/thing", params={"id": 1})
        client.close()

    assert first == {"value": 42}
    assert second == {"value": 42}
    assert route.call_count == 1


def test_rate_limit_sleeps_between_calls(tmp_path, monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    with respx.mock:
        respx.get("https://example.test/api/a").mock(
            return_value=httpx.Response(200, json={"a": 1})
        )
        respx.get("https://example.test/api/b").mock(
            return_value=httpx.Response(200, json={"b": 1})
        )
        client = CachedClient(
            base_url="https://example.test",
            cache_dir=tmp_path,
            min_interval_seconds=2.0,
        )
        client.get_json("/api/a")
        client.get_json("/api/b")
        client.close()

    assert sleep_calls
    assert sleep_calls[0] > 1.9


def test_custom_headers_sent(tmp_path):
    with respx.mock:
        route = respx.get("https://example.test/api/thing").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        client = CachedClient(
            base_url="https://example.test",
            cache_dir=tmp_path,
            headers={"User-Agent": "TestAgent/1.0"},
        )
        client.get_json("/api/thing")
        client.close()

    assert route.calls.last.request.headers["User-Agent"] == "TestAgent/1.0"
