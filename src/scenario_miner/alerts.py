"""Webhook alerts for failed pipeline runs (local alert inbox by default, or Slack)."""

import logging

import httpx

log = logging.getLogger(__name__)


def build_alert_payload(
    flow: str, task: str, drop: str, error: str, attempts: int, run_url: str
) -> dict:
    """JSON body for the alert; `text` makes it a valid Slack incoming-webhook message too."""
    text = (
        f"Pipeline failure: flow {flow}, task {task} on {drop} failed after {attempts} attempts: "
        f"{error}. Run: {run_url}"
    )
    return {
        "flow": flow,
        "task": task,
        "drop": drop,
        "error": error,
        "attempts": attempts,
        "run_url": run_url,
        "text": text,
    }


def _redact(url: str) -> str:
    """Scheme and host only: a webhook URL's path is a secret (Slack puts its token there)."""
    try:
        parsed = httpx.URL(url)
        return f"{parsed.scheme}://{parsed.host}"
    except Exception:  # noqa: BLE001 - an unparsable URL is still logged, just not shown
        return "<invalid url>"


def post_alert(url: str, payload: dict, timeout: float = 5.0) -> bool:
    """POST the payload; True on a 2xx answer. Never raises: a failure is logged, so a broken
    alert channel cannot mask the failure being reported. Logs never contain the URL's path."""
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:  # its message repeats the full URL: not logged
        log.warning("alert delivery failed (%s): HTTP %d", _redact(url), exc.response.status_code)
        return False
    except Exception as exc:  # noqa: BLE001 - any delivery problem must stay non-fatal
        log.warning("alert delivery failed (%s): %s", _redact(url), type(exc).__name__)
        return False
    return True
