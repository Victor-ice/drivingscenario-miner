"""The UI's only door to the API: every HTTP call lives here."""

import os

import httpx


class ApiError(Exception):
    """A readable failure (API down, bad request) the page can show as text."""


def _base() -> str:
    return os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def _get(path: str, params: dict | None = None) -> httpx.Response:
    try:
        resp = httpx.get(_base() + path, params=params, timeout=60)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {_base()}: {exc}") from exc
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(f"API returned {resp.status_code}: {detail}")
    return resp


def _params(channel: str | None, tags: list[str], limit: int, hide: bool = False) -> dict:
    params: dict = {"limit": limit, "tags": list(tags)}
    if hide:
        params["hide_near_duplicates"] = "true"
    if channel:
        params["channel"] = channel
    return params


def search(
    q: str, channel: str | None, tags: list[str], limit: int, hide_near_duplicates: bool = False
) -> list[dict]:
    return _get("/search", {"q": q, **_params(channel, tags, limit, hide_near_duplicates)}).json()


def scenarios(
    tags: list[str], channel: str | None, limit: int, hide_near_duplicates: bool = False
) -> list[dict]:
    return _get("/scenarios", _params(channel, tags, limit, hide_near_duplicates)).json()


def tags() -> list[dict]:
    return _get("/tags").json()


def coverage() -> dict:
    return _get("/coverage").json()


def image_url(hit: dict) -> str:
    return _base() + hit["image_url"]


def image_bytes(hit: dict) -> bytes | None:
    """Fetch the JPEG through the client (the browser cannot reach `api:8000`)."""
    try:
        return _get(hit["image_url"]).content
    except ApiError:
        return None
