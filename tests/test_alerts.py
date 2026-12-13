import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scenario_miner.alerts import build_alert_payload, post_alert

PAYLOAD_ARGS = {
    "flow": "process-drop",
    "task": "index_new_frames",
    "drop": "drop2",
    "error": "OperationalError: connection refused",
    "attempts": 4,
    "run_url": "http://localhost:4200/runs/flow-run/abc",
}


@pytest.fixture
def receiver():
    """A local HTTP receiver on a free port; yields (url, received bodies, set_status)."""
    received: list[dict] = []
    status = {"code": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(json.loads(body))
            self.send_response(status["code"])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/alert", received, status
    server.shutdown()
    server.server_close()


def test_post_alert_delivers_payload(receiver):
    url, received, _ = receiver
    payload = build_alert_payload(**PAYLOAD_ARGS)
    assert post_alert(url, payload) is True
    assert received == [payload]


def test_post_alert_unreachable_returns_false_without_raising(caplog):
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    payload = build_alert_payload(**PAYLOAD_ARGS)
    assert post_alert(f"http://127.0.0.1:{port}/alert", payload, timeout=1.0) is False
    assert "alert delivery failed" in caplog.text


def test_post_alert_error_status_returns_false(receiver, caplog):
    url, received, status = receiver
    status["code"] = 500
    assert post_alert(url, build_alert_payload(**PAYLOAD_ARGS)) is False
    assert len(received) == 1
    assert "alert delivery failed" in caplog.text


def test_payload_has_slack_text():
    payload = build_alert_payload(**PAYLOAD_ARGS)
    assert {k: payload[k] for k in PAYLOAD_ARGS} == PAYLOAD_ARGS
    assert set(payload) == set(PAYLOAD_ARGS) | {"text"}
    text = payload["text"]
    for value in ("process-drop", "index_new_frames", "drop2", "4 attempts", "connection refused"):
        assert value in text
    assert PAYLOAD_ARGS["run_url"] in text


SECRET_PATH = "/services/T000/B000/s3cr3tt0k3n"


def test_post_alert_logs_host_but_not_the_secret_path(receiver, caplog):
    url, _, status = receiver
    secret_url = url.replace("/alert", SECRET_PATH)
    status["code"] = 403
    assert post_alert(secret_url, build_alert_payload(**PAYLOAD_ARGS)) is False
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    unreachable = f"http://127.0.0.1:{port}{SECRET_PATH}"
    assert post_alert(unreachable, build_alert_payload(**PAYLOAD_ARGS), timeout=1.0) is False
    assert caplog.text.count("alert delivery failed (http://127.0.0.1)") == 2
    assert "s3cr3tt0k3n" not in caplog.text
    assert "/services" not in caplog.text
