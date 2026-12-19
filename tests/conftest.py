import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from sqlalchemy import make_url

import scenario_miner
from scenario_miner.config import get_settings
from scenario_miner.db import Base, init_db, make_engine
from tests.fixtures import add_maps_and_can, make_dataset
from tests.tcp_forwarder import TcpForwarder

REPO_ROOT = Path(scenario_miner.__file__).resolve().parents[2]
PIPELINE_UI_URL = "http://localhost:4200"
PIPELINE_DROPS = """
[[drop]]
name = "d1"
scenes = ["scene-0001"]

[[drop]]
name = "d2"
scenes = ["scene-0002"]
"""


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return make_dataset(tmp_path / "nuscenes")


@pytest.fixture(scope="session")
def _engine():
    url = os.environ["TEST_DATABASE_URL"]
    eng = make_engine(url)
    yield eng
    eng.dispose()


@pytest.fixture
def engine(_engine):
    Base.metadata.drop_all(_engine)
    init_db(_engine)
    yield _engine
    _engine.dispose()


# --- the Prefect flow (tests/test_pipeline.py, tests/test_cli_pipeline.py) -------------------


@pytest.fixture(scope="session")
def prefect_harness():
    from prefect.testing.utilities import prefect_test_harness

    # Prefect's default 30 s start-up limit is too tight on a slow or busy laptop (the
    # temporary server has measured 50-65 s there); a slow start is not a test failure.
    with prefect_test_harness(server_startup_timeout=120):
        yield


class Receiver:
    """A local HTTP endpoint that records every POST (path, JSON body)."""

    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                receiver.requests.append((self.path, json.loads(body or b"null")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def bodies(self, path: str) -> list[dict]:
        return [body for p, body in self.requests if p == path]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def receiver():
    r = Receiver()
    yield r
    r.close()


@pytest.fixture
def forwarder():
    url = make_url(os.environ["TEST_DATABASE_URL"])
    fwd = TcpForwarder(url.host, url.port or 5432)
    fwd.start()
    yield fwd
    fwd.stop()


@pytest.fixture
def run_env(prefect_harness, engine, dataset_root, tmp_path, monkeypatch, forwarder, receiver):
    """Settings for the flow: fixture data, two one-scene drops, fast retries, DB via forwarder."""
    from scenario_miner import pipeline

    data = add_maps_and_can(dataset_root)
    drops = tmp_path / "drops.toml"
    drops.write_text(PIPELINE_DROPS)
    db_url = make_url(os.environ["TEST_DATABASE_URL"]).set(host="127.0.0.1", port=forwarder.port)
    env = {
        "PIPELINE_DATABASE_URL": db_url.render_as_string(hide_password=False),
        "NUSCENES_ROOT": str(data),
        "NUSCENES_VERSION": "v1.0-mini",
        "EMBEDDER": "hash",
        "RETRY_DELAYS": "[0.2, 0.4, 0.8]",
        "OUTAGE_SECONDS": "0.5",
        "ALERT_WEBHOOK_URL": f"{receiver.url}/alert",
        "PREFECT_UI_URL": PIPELINE_UI_URL,
        "DROPS_FILE": str(drops),
        "REPO_ROOT": str(REPO_ROOT),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # the injected outage acts on the forwarder instead of toxiproxy
    monkeypatch.setattr(pipeline, "make_outage", lambda settings: forwarder)
    get_settings.cache_clear()
    yield data
    get_settings.cache_clear()
