"""A local alert inbox: the default target of the pipeline's failure webhook.

`POST /alert` stores the JSON alert and prints `ALERT: <text>` (visible in
`docker compose logs alert-inbox`); `GET /alerts` returns the last 20, oldest first. Alerts
live in memory only: the inbox exists to show that an alert was sent, not to keep them.
Run: `uvicorn scenario_miner.alert_inbox:app --host 0.0.0.0 --port 8600`.
"""

import json
from collections import deque
from datetime import UTC, datetime
from typing import Any

from fastapi import Body, FastAPI

MAX_ALERTS = 20


def create_app() -> FastAPI:
    """A fresh inbox (its own empty alert list)."""
    inbox = FastAPI(title="Scenario Miner alert inbox")
    alerts: deque[dict[str, Any]] = deque(maxlen=MAX_ALERTS)

    @inbox.post("/alert")
    def receive(alert: dict[str, Any] = Body(...)) -> dict[str, bool]:  # noqa: B008
        text = alert.get("text") or json.dumps(alert)
        alerts.append({**alert, "text": text, "received_at": datetime.now(UTC).isoformat()})
        print(f"ALERT: {text}", flush=True)
        return {"ok": True}

    @inbox.get("/alerts")
    def list_alerts() -> list[dict[str, Any]]:
        return list(alerts)

    return inbox


app = create_app()
