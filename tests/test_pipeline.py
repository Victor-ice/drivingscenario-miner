"""End to end: the Prefect flow process_drop on the fixture data, with real network faults.

The flow's database traffic goes through an in-process TcpForwarder; pausing it refuses
connections for real (no exception raised by our own code). Runs without a Prefect server
(prefect_test_harness). Settings are overridden through environment variables, with the
get_settings() cache cleared around every test.
"""

import json
import logging
import os
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import task_run as current_task_run
from prefect.testing.utilities import prefect_test_harness
from sqlalchemy import exc as sa_exc
from sqlalchemy import make_url, text

import scenario_miner
from scenario_miner import near_duplicates, pipeline
from scenario_miner.config import get_settings
from scenario_miner.nuscenes import load_tables
from scenario_miner.outage import ToxiproxyOutage
from scenario_miner.tags.thresholds import RULES_VERSION
from tests.fixtures import add_maps_and_can
from tests.tcp_forwarder import TcpForwarder

pytestmark = pytest.mark.pipeline

REPO_ROOT = Path(scenario_miner.__file__).resolve().parents[2]
UI_URL = "http://localhost:4200"
TASKS = (
    "ingest_new_scenes",
    "index_new_frames",
    "tag_new_scenes",
    "mark_near_duplicates_task",
    "snapshot_drop",
)
DROPS = """
[[drop]]
name = "d1"
scenes = ["scene-0001"]

[[drop]]
name = "d2"
scenes = ["scene-0002"]
"""


@pytest.fixture(scope="session")
def prefect_harness():
    with prefect_test_harness():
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
    data = add_maps_and_can(dataset_root)
    drops = tmp_path / "drops.toml"
    drops.write_text(DROPS)
    db_url = make_url(os.environ["TEST_DATABASE_URL"]).set(host="127.0.0.1", port=forwarder.port)
    env = {
        "PIPELINE_DATABASE_URL": db_url.render_as_string(hide_password=False),
        "NUSCENES_ROOT": str(data),
        "NUSCENES_VERSION": "v1.0-mini",
        "EMBEDDER": "hash",
        "RETRY_DELAYS": "[0.2, 0.4, 0.8]",
        "OUTAGE_SECONDS": "0.5",
        "ALERT_WEBHOOK_URL": f"{receiver.url}/alert",
        "PREFECT_UI_URL": UI_URL,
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


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def task_logs():
    """Messages logged by tasks through Prefect's run logger."""
    handler = ListHandler()
    logger = logging.getLogger("prefect.task_runs")
    logger.addHandler(handler)
    yield handler.messages
    logger.removeHandler(handler)


def scalar(engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar()


def scene_frames(engine, scene: str) -> int:
    return scalar(
        engine,
        "SELECT count(*) FROM frames f JOIN samples s ON s.token = f.sample_token "
        "JOIN scenes sc ON sc.token = s.scene_token WHERE sc.name = :n",
        n=scene,
    )


def members(engine, version: int) -> set[str]:
    with engine.connect() as conn:
        return set(
            conn.execute(
                text("SELECT sample_token FROM snapshot_members WHERE version = :v"), {"v": version}
            ).scalars()
        )


@contextmanager
def connection_dropped_once(engine, table: str):
    """The first INSERT statement into `table` kills its own database connection (a real
    mid-write connection loss); yields a function returning how often the trigger fired."""
    with engine.begin() as conn:
        conn.execute(text("CREATE SEQUENCE pipeline_test_fail_once"))
        conn.execute(
            text(
                """
                CREATE FUNCTION pipeline_test_drop_connection() RETURNS trigger
                LANGUAGE plpgsql AS $$
                BEGIN
                    IF nextval('pipeline_test_fail_once') = 1 THEN
                        PERFORM pg_terminate_backend(pg_backend_pid());
                    END IF;
                    RETURN NULL;
                END $$
                """
            )
        )
        conn.execute(
            text(
                f"CREATE TRIGGER drop_connection_once AFTER INSERT ON {table} "
                "FOR EACH STATEMENT EXECUTE FUNCTION pipeline_test_drop_connection()"
            )
        )
    try:
        yield lambda: scalar(engine, "SELECT last_value FROM pipeline_test_fail_once")
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP TRIGGER IF EXISTS drop_connection_once ON {table}"))
            conn.execute(text("DROP FUNCTION IF EXISTS pipeline_test_drop_connection()"))
            conn.execute(text("DROP SEQUENCE IF EXISTS pipeline_test_fail_once"))


def test_two_drops_create_v1_then_v2(run_env, engine, receiver):
    r1 = pipeline.process_drop("d1")
    assert r1.drop == "d1" and r1.unchanged_version is None
    assert r1.snapshot.version == 1 and r1.snapshot.drop_name == "d1"
    assert r1.new_scenes == 1
    assert r1.index.total == scene_frames(engine, "scene-0001") > 0
    assert r1.attempts == {name: 1 for name in TASKS}
    assert r1.diff["new_scenes"] == 1

    r2 = pipeline.process_drop("d2")
    assert r2.snapshot.version == 2 and r2.new_scenes == 1
    # incremental: only drop 2's frames were embedded in the second run
    assert r2.index.total == scene_frames(engine, "scene-0002") > 0
    assert r2.diff["new_frames"] == scene_frames(engine, "scene-0002")
    assert r2.snapshot.rules_version == RULES_VERSION
    assert r2.snapshot.embedder == "hash-512"
    assert members(engine, 2) == {"sample-1-1", "sample-1-2", "sample-2-1", "sample-2-2"}
    assert members(engine, 1) == {"sample-1-1", "sample-1-2"}
    assert scalar(engine, "SELECT count(*) FROM frames WHERE embedding IS NULL") == 0
    assert receiver.bodies("/alert") == []


def test_near_duplicates_cover_all_snapshot_members(run_env, engine, monkeypatch):
    # cut-off -1: every frame after the first of each scene+camera is marked
    monkeypatch.setattr(near_duplicates, "NEAR_DUP_CUTOFF", -1.0)
    pipeline.process_drop("d1")
    r2 = pipeline.process_drop("d2")
    expected = near_duplicates.mark_near_duplicates(engine, {"scene-0001", "scene-0002"}, -1.0)
    with engine.connect() as conn:
        stored = set(
            conn.execute(
                text("SELECT frame_token FROM snapshot_near_duplicates WHERE version = 2")
            ).scalars()
        )
    assert expected and stored == expected  # drop 1's scene is marked in v2 too
    assert r2.snapshot.near_dup_cutoff == -1.0
    assert r2.snapshot.counts["near_duplicates"] == len(expected)


def test_rerun_of_covered_drop_is_noop_and_reports_unchanged(run_env, engine):
    pipeline.process_drop("d1")
    again = pipeline.process_drop("d1")
    assert again.unchanged_version == 1
    assert again.new_scenes == 0
    assert again.snapshot is None and again.diff is None and again.index is None
    assert again.attempts == {}  # no task ran
    assert scalar(engine, "SELECT count(*) FROM snapshots") == 1


def test_short_outage_two_failures_then_success(
    run_env, engine, receiver, forwarder, task_logs, monkeypatch
):
    # Wide margins for slow CI runners: attempt 2 starts ~0.2 s into the 1 s outage (0.8 s
    # before it ends), attempt 3 ~2.2 s in (1.2 s after it ends).
    monkeypatch.setenv("OUTAGE_SECONDS", "1.0")
    monkeypatch.setenv("RETRY_DELAYS", "[0.2, 2.0, 0.2]")
    get_settings.cache_clear()
    result = pipeline.process_drop("d1", inject_outage="short")
    assert result.attempts["index_new_frames"] == 3
    assert {k: v for k, v in result.attempts.items() if k != "index_new_frames"} == {
        name: 1 for name in TASKS if name != "index_new_frames"
    }
    assert result.snapshot.version == 1
    assert receiver.bodies("/alert") == []
    assert not forwarder.paused
    assert "attempt 1 failed: database unreachable (simulated outage) - retrying in 0.2 s" in (
        task_logs
    )
    assert "attempt 2 failed: database unreachable (simulated outage) - retrying in 2 s" in (
        task_logs
    )
    assert "attempt 3 succeeded" in task_logs


def test_permanent_outage_fails_flow_and_sends_exactly_one_alert(run_env, engine, receiver):
    state = pipeline.process_drop("d1", inject_outage="permanent", return_state=True)
    assert state.is_failed()
    alerts = receiver.bodies("/alert")
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["flow"] == "process_drop"
    assert alert["task"] == "index_new_frames"
    assert alert["drop"] == "d1"
    assert alert["attempts"] == 4
    assert alert["run_url"] == f"{UI_URL}/runs/flow-run/{state.state_details.flow_run_id}"
    assert "(simulated outage)" in alert["error"]
    assert "index_new_frames" in alert["text"]
    assert scalar(engine, "SELECT count(*) FROM snapshots") == 0


def test_proxy_re_enabled_after_permanent_outage(run_env, engine, forwarder):
    state = pipeline.process_drop("d1", inject_outage="permanent", return_state=True)
    assert state.is_failed()
    assert not forwarder.paused
    with socket.create_connection(("127.0.0.1", forwarder.port), timeout=2):
        pass  # listening again
    later = pipeline.process_drop("d1")
    assert later.snapshot is not None and later.snapshot.version == 1


def test_rerun_after_failed_run_finishes_the_drop(run_env, engine):
    failed = pipeline.process_drop("d1", inject_outage="permanent", return_state=True)
    assert failed.is_failed()
    # ingest finished before the index task failed; nothing was embedded or tagged
    assert scalar(engine, "SELECT count(*) FROM scenes") == 1
    assert scalar(engine, "SELECT count(*) FROM frames WHERE embedding IS NOT NULL") == 0
    assert scalar(engine, "SELECT count(*) FROM processed_steps") == 0

    rerun = pipeline.process_drop("d1")
    assert rerun.snapshot.version == 1 and rerun.new_scenes == 1
    assert rerun.index.total == scene_frames(engine, "scene-0001")
    assert scalar(engine, "SELECT count(*) FROM frames WHERE embedding IS NULL") == 0
    assert scalar(engine, "SELECT count(*) FROM processed_steps WHERE step = 'tag'") == 1
    assert members(engine, 1) == {"sample-1-1", "sample-1-2"}


def test_retried_ingest_after_mid_write_failure_has_no_duplicates(run_env, engine, task_logs):
    # The first INSERT into frames kills its own database connection: scenes and samples were
    # already written in that transaction, so attempt 1 dies mid-write for real.
    with connection_dropped_once(engine, "frames") as fired_count:
        result = pipeline.process_drop("d1")
        fired = fired_count()

    # fired once on attempt 1 (killing it), then once per frame row of attempt 2's executemany
    assert fired > 1
    assert result.attempts["ingest_new_scenes"] == 2
    assert "attempt 1 failed: database unreachable - retrying in 0.2 s" in task_logs
    tables = load_tables(run_env, "v1.0-mini")
    scene = next(s for s in tables.scenes if s.name == "scene-0001")
    samples = {s.token for s in tables.samples if s.scene_token == scene.token}
    expected = {
        "scenes": 1,
        "samples": len(samples),
        "frames": sum(f.sample_token in samples for f in tables.frames),
        "annotations": sum(a.sample_token in samples for a in tables.annotations),
    }
    actual = {table: scalar(engine, f"SELECT count(*) FROM {table}") for table in expected}
    assert actual == expected
    assert result.snapshot.version == 1


def test_alert_failure_does_not_mask_flow_failure(run_env, monkeypatch, caplog):
    with socket.socket() as s:  # a port with nothing listening
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    monkeypatch.setenv("ALERT_WEBHOOK_URL", f"http://127.0.0.1:{dead_port}/alert")
    get_settings.cache_clear()
    with caplog.at_level(logging.WARNING, logger="scenario_miner.alerts"):
        state = pipeline.process_drop("d1", inject_outage="permanent", return_state=True)
    assert state.is_failed()
    error = state.result(raise_on_failure=False)
    assert isinstance(error, sa_exc.OperationalError)
    assert any("alert delivery failed" in r.getMessage() for r in caplog.records)


def test_toxiproxy_outage_toggles_the_proxy(receiver):
    outage = ToxiproxyOutage(receiver.url)
    outage.disable()
    outage.enable()
    assert receiver.requests == [
        ("/proxies/postgres", {"enabled": False}),
        ("/proxies/postgres", {"enabled": True}),
    ]


def test_real_failure_after_outage_is_not_labelled_simulated(run_env, engine, task_logs):
    # A run with a short injected outage; after the route is back, tagging loses its
    # connection for real (mid-write). That failure must not be called simulated.
    with connection_dropped_once(engine, "processed_steps") as fired_count:
        result = pipeline.process_drop("d1", inject_outage="short")
        assert fired_count() > 1
    assert result.attempts["tag_new_scenes"] == 2
    assert "attempt 1 failed: database unreachable - retrying in 0.2 s" in task_logs
    simulated = [m for m in task_logs if "(simulated outage)" in m and "failed" in m]
    assert len(simulated) == result.attempts["index_new_frames"] - 1  # only the index failures
    assert result.snapshot.version == 1


@task(retries=1, retry_delay_seconds=0, cache_policy=NO_CACHE, persist_result=False)
def _recovering_task() -> int:
    def work(engine):
        if current_task_run.run_count == 1:
            raise RuntimeError("first attempt fails")
        return 1

    return pipeline._attempt("recovering_task", work)


@flow(name="probe_flow", on_failure=[pipeline._alert_on_failure], persist_result=False)
def _probe_flow(drop_name: str) -> None:
    _recovering_task()
    raise ValueError("a flow step after the tasks failed")


def test_recovered_task_is_not_blamed_for_a_later_failure(run_env, receiver):
    state = _probe_flow("d1", return_state=True)
    assert state.is_failed()
    alerts = receiver.bodies("/alert")
    assert len(alerts) == 1
    assert alerts[0]["task"] == "probe_flow"  # not the task that failed once and recovered
    assert "ValueError" in alerts[0]["error"]


class SlowOutage:
    """enable() takes a while and complains when the route is already up (like a racing
    second caller would see)."""

    def __init__(self):
        self.enabled = False
        self.calls = 0

    def disable(self):
        self.enabled = False

    def enable(self):
        self.calls += 1
        time.sleep(0.2)
        if self.enabled:
            raise RuntimeError("already enabled")
        self.enabled = True


def test_restore_runs_once_when_timer_and_finally_race(caplog):
    outage = SlowOutage()
    run = pipeline._RunState(outage_active=True)
    restorer = pipeline._Restorer(outage, run, logging.getLogger("test.restore"))
    callers = [threading.Thread(target=restorer.restore) for _ in range(2)]
    with caplog.at_level(logging.INFO, logger="test.restore"):
        for t in callers:
            t.start()
        for t in callers:
            t.join()
    assert outage.calls == 1
    assert outage.enabled and not run.outage_active
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
