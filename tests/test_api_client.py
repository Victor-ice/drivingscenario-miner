"""api_client against an httpx MockTransport (no network)."""

import httpx
import pytest

from scenario_miner.ui import api_client


def _client(monkeypatch, handler):
    transport = httpx.MockTransport(handler)

    def fake_get(url, params=None, timeout=None):
        with httpx.Client(transport=transport) as client:
            return client.get(url, params=params)

    monkeypatch.setattr(api_client.httpx, "get", fake_get)
    monkeypatch.setenv("API_URL", "http://api:8000")


def test_422_detail_is_surfaced(monkeypatch):
    _client(monkeypatch, lambda r: httpx.Response(422, json={"detail": "q must not be blank"}))
    with pytest.raises(api_client.ApiError, match="422.*q must not be blank"):
        api_client.search("x", None, [], 5)


def test_connection_error_is_readable(monkeypatch):
    def boom(request):
        raise httpx.ConnectError("refused")

    _client(monkeypatch, boom)
    with pytest.raises(api_client.ApiError, match="Cannot reach the API at http://api:8000"):
        api_client.tags()


def test_channel_omitted_when_all_and_sent_when_set(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.params)
        return httpx.Response(200, json=[])

    _client(monkeypatch, handler)
    api_client.scenarios(["cyclist"], None, 5)
    api_client.scenarios(["cyclist", "night"], "CAM_BACK", 5)
    assert "channel" not in seen[0] and seen[0].get_list("tags") == ["cyclist"]
    assert seen[1]["channel"] == "CAM_BACK" and seen[1].get_list("tags") == ["cyclist", "night"]
