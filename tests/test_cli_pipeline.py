"""The pipeline CLI: drop summaries, demo, snapshots, verify, export, reset-demo, Compose file.

The run-drop / demo tests run the real Prefect flow on the fixture data (run_env in
conftest.py: database through an in-process TCP forwarder that the injected outage pauses).
"""

import json
import os
import socket
import threading
import time
import tomllib
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import uvicorn
import yaml
from sqlalchemy import text
from typer.testing import CliRunner

from scenario_miner import alert_inbox
from scenario_miner.cli import app as cli_app
from scenario_miner.cli import (
    ensure_route_up,
    render_drop_summary,
    render_drops_header,
    render_unchanged,
)
from scenario_miner.config import get_settings
from scenario_miner.drops import Drop
from scenario_miner.index import IndexResult
from scenario_miner.pipeline import DropResult
from scenario_miner.snapshots import SnapshotInfo, code_fingerprint
from scenario_miner.tags.thresholds import RULES_VERSION
from tests.conftest import PIPELINE_UI_URL, REPO_ROOT
from tests.test_snapshots import make_repo, process, snap

COMPOSE = REPO_ROOT / "docker-compose.yml"
PREFECT_NOISE = ("Task run failed", "Retry 1/3", "Traceback", "Finished in state", "psycopg")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def invoke(*args: str):
    get_settings.cache_clear()
    try:
        return CliRunner().invoke(cli_app, list(args))
    finally:
        get_settings.cache_clear()


def count(engine, table: str) -> int:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT count(*) FROM {table}")).scalar()


# --- summary rendering ------------------------------------------------------------------------


def _snapshot_info(version: int = 2) -> SnapshotInfo:
    return SnapshotInfo(
        version=version,
        drop_name="drop2",
        counts={"scenes": 10, "frames": 2424, "near_duplicates": 410},
        git_commit="78b20f8" + "0" * 33,
        code_fingerprint="a1b2c3d" + "f" * 57,
        rules_version="rules-v2",
        embedder="ViT-B-32/laion2b_s34b_b79k",
        near_dup_cutoff=0.95,
        created_at=datetime(2026, 12, 14, 10, 30, tzinfo=UTC),
    )


def test_drop_summary_format():
    result = DropResult(
        drop="drop2",
        new_scenes=5,
        snapshot=_snapshot_info(),
        diff={
            "new_scenes": 5,
            "new_frames": 1212,
            # deliberately not in order: the summary sorts by delta, descending
            "tag_deltas": {"first_in_line": 31, "night": 108, "rain": -2},
            "near_duplicates_marked": 410,
        },
        index=IndexResult(computed=0, cached=1212),
        attempts={"index_new_frames": 3},
        unchanged_version=None,
    )
    lines = render_drop_summary(result, f"{PIPELINE_UI_URL}/runs/flow-run/abc-123")
    assert lines == [
        "drop2: 5 new scenes, 1,212 frames",
        "  embeddings: 1,212 (1,212 from cache, 0 computed)",
        "  new tags: night +108, first_in_line +31, rain -2",
        "  near-duplicates marked: 410",
        "  snapshot v2 saved (code a1b2c3d, rules-v2, ViT-B-32/laion2b_s34b_b79k)",
        "  dashboard: http://localhost:4200/runs/flow-run/abc-123",
    ]


def test_drop_summary_without_tag_changes_says_none():
    result = DropResult(
        "drop1",
        1,
        _snapshot_info(1),
        {"new_scenes": 1, "new_frames": 4, "tag_deltas": {}, "near_duplicates_marked": 0},
        IndexResult(computed=4, cached=0),
        {},
        None,
    )
    lines = render_drop_summary(result, None)
    assert lines[0] == "drop1: 1 new scene, 4 frames"
    assert "  new tags: none" in lines
    assert not any(line.startswith("  dashboard:") for line in lines)


def test_drops_header_labels_the_split_as_simulated_arrival():
    drops = [Drop("drop1", ("scene-0061", "scene-0103")), Drop("drop2", ("scene-0796",))]
    assert render_drops_header(drops, "v1.0-mini") == (
        "drops: simulated arrival of recordings "
        "(nuScenes v1.0-mini split into 2 drops by scene name)"
    )


def test_unchanged_line_exact():
    result = DropResult("drop1", 0, None, None, None, {}, 1)
    assert render_unchanged(result) == "drop1: 0 new scenes, snapshot v1 unchanged"


# --- reset-demo -------------------------------------------------------------------------------

RESET_TABLES = (
    "scenes",
    "samples",
    "frames",
    "annotations",
    "ego_states",
    "tags",
    "frame_similarity",
    "processed_steps",
    "snapshots",
    "snapshot_members",
    "snapshot_near_duplicates",
)


@pytest.fixture
def cli_env(monkeypatch, dataset_root):
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setenv("NUSCENES_VERSION", "v1.0-mini")
    monkeypatch.setenv("TOXIPROXY_URL", f"http://127.0.0.1:{_free_port()}")


@pytest.fixture
def snapshot_env(engine, cli_env, dataset_root, tmp_path, monkeypatch):
    """Snapshots v1 (d1) and v2 (d2) on the fixture data, made without the flow."""
    from tests.fixtures import add_maps_and_can

    data = add_maps_and_can(dataset_root)
    repo = make_repo(tmp_path / "repo")
    process(engine, data, {"scene-0001"})
    snap(engine, data, repo, "d1")
    process(engine, data, {"scene-0002"})
    snap(engine, data, repo, "d2")
    monkeypatch.setenv("NUSCENES_ROOT", str(data))
    monkeypatch.setenv("REPO_ROOT", str(repo))
    monkeypatch.setenv("DROPS_FILE", str(repo / "drops.toml"))
    return repo


def test_reset_demo_requires_yes_and_keeps_cache(engine, snapshot_env):
    with engine.begin() as conn:  # rows in every table, foreign keys included
        conn.execute(
            text(
                "INSERT INTO snapshot_near_duplicates (version, frame_token) "
                "SELECT 2, token FROM frames ORDER BY token LIMIT 1"
            )
        )
        conn.execute(
            text(
                "INSERT INTO frame_similarity (frame_token, prev_frame_token, cosine) "
                "SELECT f2.token, f1.token, 0.5 FROM frames f1, frames f2 "
                "WHERE f1.token < f2.token LIMIT 1"
            )
        )
    before = {table: count(engine, table) for table in RESET_TABLES}
    assert all(before.values()), before
    cache = count(engine, "embedding_cache")
    assert cache > 0

    dry = invoke("reset-demo")
    assert dry.exit_code == 1
    assert "--yes" in dry.output
    for table in RESET_TABLES:
        assert f"{table}: {before[table]:,}" in dry.output
    assert {table: count(engine, table) for table in RESET_TABLES} == before  # nothing deleted

    done = invoke("reset-demo", "--yes")
    assert done.exit_code == 0, done.output
    assert {table: count(engine, table) for table in RESET_TABLES} == dict.fromkeys(RESET_TABLES, 0)
    assert count(engine, "embedding_cache") == cache
    assert f"kept: embedding_cache ({cache:,} cached embeddings)" in done.output


def test_reset_demo_after_vlm_tag_clears_vlm_answers(engine, snapshot_env):
    """vlm_answers points at samples: reset-demo must empty it first, and say what that costs."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO vlm_answers (sample_token, version, raw, answers, ok) "
                "SELECT token, 'model@12345678+pabcdef12', '{}', NULL, false "
                "FROM samples ORDER BY token LIMIT 1"
            )
        )
    assert count(engine, "vlm_answers") == 1
    cache = count(engine, "embedding_cache")

    dry = invoke("reset-demo")
    assert dry.exit_code == 1
    assert "vlm_answers: 1" in dry.output
    assert "about 2 hours" in dry.output
    assert count(engine, "vlm_answers") == 1

    done = invoke("reset-demo", "--yes")
    assert done.exit_code == 0, done.output
    assert count(engine, "vlm_answers") == 0
    assert count(engine, "samples") == 0
    assert count(engine, "embedding_cache") == cache

    help_text = invoke("reset-demo", "--help").output
    assert "VLM answers" in help_text and "embedding cache" in help_text


# --- snapshots / verify / export --------------------------------------------------------------


def test_snapshots_table_lists_versions(engine, snapshot_env):
    result = invoke("snapshots")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    header = lines[0].split()
    assert header[:2] == ["version", "drop"]
    for column in ("created", "scenes", "frames", "near-duplicates", "code", "git"):
        assert column in header
    fingerprint = code_fingerprint(snapshot_env / "src" / "scenario_miner")[:7]
    rows = [line.split() for line in lines[1:] if line.strip()]
    assert [r[0] for r in rows] == ["v1", "v2"]
    assert [r[1] for r in rows] == ["d1", "d2"]
    v1, v2 = rows
    assert fingerprint in v1 and "aaaaaaa" in v1  # code fingerprint and git commit, short
    assert "1" in v1[2:] and "2" in v2[2:]  # scenes
    frames = count(engine, "frames")
    assert f"{frames:,}" in v2


def test_snapshots_table_when_empty(engine, cli_env):
    result = invoke("snapshots")
    assert result.exit_code == 0
    assert "no snapshots yet" in result.output


def test_verify_cli_exit_codes(engine, snapshot_env):
    ok = invoke("verify", "v2")
    assert ok.exit_code == 0, ok.output
    assert "verify v2: OK" in ok.output
    assert "tags rebuilt:" in ok.output

    plain = invoke("verify", "1")
    assert plain.exit_code == 0, plain.output

    missing = invoke("verify", "v9")
    assert missing.exit_code == 1
    assert "snapshot v9 does not exist" in missing.output

    with engine.begin() as conn:  # a stored embedding no longer matches its image
        conn.execute(text("UPDATE frames SET embedding = array_fill(1, ARRAY[512])::vector"))
    failed = invoke("verify", "v2")
    assert failed.exit_code == 1
    assert "verify v2: FAILED" in failed.output


def test_verify_rejects_a_bad_version(engine, cli_env):
    assert invoke("verify", "latest").exit_code != 0


def test_export_snapshot_writes_manifest(engine, snapshot_env, tmp_path):
    out = tmp_path / "manifests"
    result = invoke("export-snapshot", "v1", "--out-dir", str(out))
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "v1.json").read_text())
    assert manifest["version"] == 1 and manifest["drop_name"] == "d1"
    assert "v1.json" in result.output
    assert invoke("export-snapshot", "v7", "--out-dir", str(out)).exit_code == 1


# --- toxiproxy route left down by a killed run (task 5 m-3) -----------------------------------


class FakeToxiproxy:
    """GET /proxies/postgres -> {"enabled": ...}; POST records the body and applies it."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.posts: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, body: dict):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply({"name": "postgres", "enabled": fake.enabled})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.posts.append(body)
                fake.enabled = body["enabled"]
                self._reply({"name": "postgres", "enabled": fake.enabled})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_route_left_down_is_re_enabled():
    proxy = FakeToxiproxy(enabled=False)
    try:
        message = ensure_route_up(proxy.url)
    finally:
        proxy.close()
    assert proxy.posts == [{"enabled": True}]
    assert message is not None and "re-enabled" in message


def test_route_already_up_is_left_alone():
    proxy = FakeToxiproxy(enabled=True)
    try:
        assert ensure_route_up(proxy.url) is None
    finally:
        proxy.close()
    assert proxy.posts == []


def test_unreachable_toxiproxy_is_skipped():
    assert ensure_route_up(f"http://127.0.0.1:{_free_port()}") is None
    assert ensure_route_up("") is None


# --- run-drop / demo through the real flow ----------------------------------------------------


@pytest.fixture
def flow_env(run_env, cli_env, monkeypatch):
    monkeypatch.setenv("NUSCENES_ROOT", str(run_env))
    return run_env


def scene_frames(engine, scene: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT count(*) FROM frames f JOIN samples s ON s.token = f.sample_token "
                "JOIN scenes sc ON sc.token = s.scene_token WHERE sc.name = :n"
            ),
            {"n": scene},
        ).scalar()


@pytest.mark.pipeline
def test_run_drop_short_outage_prints_attempts_and_summary_without_prefect_noise(
    flow_env, engine, monkeypatch
):
    monkeypatch.setenv("OUTAGE_SECONDS", "1.0")  # same margins as test_pipeline's outage test
    monkeypatch.setenv("RETRY_DELAYS", "[0.2, 2.0, 0.2]")
    result = invoke("run-drop", "d1", "--inject-outage", "short")
    assert result.exit_code == 0, result.output
    out = result.output
    frames = scene_frames(engine, "scene-0001")
    fingerprint = code_fingerprint(REPO_ROOT / "src" / "scenario_miner")[:7]
    expected_in_order = [
        "  attempt 1 failed: database unreachable (simulated outage) - retrying in 0.2 s",
        "  attempt 2 failed: database unreachable (simulated outage) - retrying in 2 s",
        "  attempt 3 succeeded",
        f"d1: 1 new scene, {frames:,} frames",
        f"  embeddings: {frames:,} (0 from cache, {frames:,} computed)",
        f"  snapshot v1 saved (code {fingerprint}, {RULES_VERSION}, hash-512)",
        f"  dashboard: {PIPELINE_UI_URL}/runs/flow-run/",
    ]
    lines = out.splitlines()
    positions = []
    for expected in expected_in_order:
        matches = [i for i, line in enumerate(lines) if line.startswith(expected)]
        assert matches, f"missing {expected!r} in:\n{out}"
        positions.append(matches[0])
    assert positions == sorted(positions), out
    for noise in PREFECT_NOISE:
        assert noise not in out, f"Prefect noise {noise!r} in:\n{out}"


@pytest.mark.pipeline
def test_demo_runs_both_drops_then_the_first_again(flow_env, engine):
    result = invoke("demo")
    assert result.exit_code == 0, result.output
    out = result.output.splitlines()
    # the drop split is a simulation, and the output says so before any drop runs
    assert out[0] == (
        "drops: simulated arrival of recordings "
        "(nuScenes v1.0-mini split into 2 drops by scene name)"
    )
    assert any(line.startswith("d1: 1 new scene,") for line in out)
    assert any(line.startswith("d2: 1 new scene,") for line in out)
    # the latest snapshot (v2) already covers d1, so no v3 is made
    assert out[-1] == "d1: 0 new scenes, snapshot v2 unchanged"
    assert count(engine, "snapshots") == 2


@contextmanager
def serve(app):
    """Run an ASGI app on a free local port in a background thread."""
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(5)


@pytest.mark.pipeline
def test_permanent_outage_prints_the_alert_from_the_inbox(flow_env, engine, monkeypatch):
    with serve(alert_inbox.create_app()) as inbox:
        monkeypatch.setenv("ALERT_WEBHOOK_URL", f"{inbox}/alert")
        result = invoke("run-drop", "d1", "--inject-outage", "permanent")
    assert result.exit_code == 1
    out = result.output
    assert "attempt 4 failed: database unreachable (simulated outage) - no retries left" in out
    assert "d1: run failed" in out
    alert_lines = [line for line in out.splitlines() if line.startswith("alert received: ")]
    assert len(alert_lines) == 1, out
    assert "index_new_frames" in alert_lines[0] and "(simulated outage)" in alert_lines[0]
    for noise in PREFECT_NOISE:
        assert noise not in out, f"Prefect noise {noise!r} in:\n{out}"
    assert count(engine, "snapshots") == 0


@pytest.mark.pipeline
def test_permanent_outage_with_unreachable_inbox_prints_a_note(flow_env, monkeypatch):
    monkeypatch.setenv("ALERT_WEBHOOK_URL", f"http://127.0.0.1:{_free_port()}/alert")
    result = invoke("run-drop", "d1", "--inject-outage", "permanent")
    assert result.exit_code == 1
    assert "alert inbox not reachable" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


@pytest.mark.pipeline
def test_failed_run_line_is_labelled_simulated_only_for_the_injected_outage(
    flow_env, forwarder, receiver
):
    injected = invoke("run-drop", "d1", "--inject-outage", "permanent")
    assert injected.exit_code == 1
    assert "d1: run failed - database unreachable (simulated outage)" in injected.output

    forwarder.pause()  # a real outage: nothing injected, so nothing may be called simulated
    try:
        real = invoke("run-drop", "d1")
    finally:
        forwarder.resume()
    assert real.exit_code == 1
    failed = [line for line in real.output.splitlines() if "run failed" in line]
    assert failed == ["d1: run failed - database unreachable"], real.output
    assert "(simulated outage)" not in real.output


@pytest.mark.pipeline
def test_outage_requested_on_a_covered_drop_is_explained_not_ignored(flow_env, receiver):
    assert invoke("run-drop", "d1").exit_code == 0
    result = invoke("run-drop", "d1", "--inject-outage", "permanent")
    assert result.exit_code == 0
    assert result.output.splitlines()[-2:] == [
        "d1: 0 new scenes, snapshot v1 unchanged",
        "  no outage injected: d1 is already covered by snapshot v1 "
        "(run scenario-miner reset-demo --yes to start over)",
    ]
    assert receiver.bodies("/alert") == []  # no outage, so no failure and no alert
    # a run without --inject-outage gets no note
    plain = invoke("run-drop", "d1")
    assert "no outage injected" not in plain.output


@pytest.mark.pipeline
def test_demo_on_covered_drops_explains_the_skipped_outage(flow_env):
    assert invoke("run-drop", "d1").exit_code == 0
    assert invoke("run-drop", "d2").exit_code == 0
    result = invoke("demo", "--inject-outage")
    assert result.exit_code == 0
    notes = [line for line in result.output.splitlines() if "no outage injected" in line]
    assert notes == [
        "  no outage injected: d2 is already covered by snapshot v2 "
        "(run scenario-miner reset-demo --yes to start over)"
    ]


@pytest.mark.pipeline
def test_webhook_url_never_appears_in_failed_run_output(flow_env, receiver, monkeypatch):
    # a Slack-style webhook (the path is the secret), served locally so nothing leaves the box
    secret = "xoxb-FAKE-TOKEN-1234567890abcdef"
    webhook = f"{receiver.url}/services/T00000000/B00000000/{secret}"
    monkeypatch.setenv("ALERT_WEBHOOK_URL", webhook)
    result = invoke("run-drop", "d1", "--inject-outage", "permanent")
    assert result.exit_code == 1
    assert len(receiver.bodies(f"/services/T00000000/B00000000/{secret}")) == 1  # it was sent
    for fragment in (secret, "/services/", "T00000000", "B00000000", webhook):
        assert fragment not in result.output, f"{fragment!r} leaked into:\n{result.output}"
    assert "alert sent to the configured webhook" in result.output


@pytest.mark.pipeline
def test_unknown_drop_fails_cleanly(flow_env):
    result = invoke("run-drop", "nope")
    assert result.exit_code == 1
    assert "nope" in result.output


# --- Compose file -----------------------------------------------------------------------------


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text())


def test_compose_ports_bound_to_localhost():
    services = _compose()["services"]
    published = [
        (name, str(port)) for name, svc in services.items() for port in svc.get("ports", [])
    ]
    assert {"prefect-server", "toxiproxy", "alert-inbox"} <= {name for name, _ in published}
    for name, port in published:
        assert port.startswith("127.0.0.1:"), f"{name} publishes {port} on all interfaces"


def test_prefect_server_image_matches_pinned_prefect():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    (pin,) = [d for d in pyproject["project"]["dependencies"] if d.startswith("prefect")]
    version = pin.split("==")[1].split()[0]
    image = _compose()["services"]["prefect-server"]["image"]
    assert image == f"prefecthq/prefect:{version}-python3.12"
    toxiproxy = _compose()["services"]["toxiproxy"]["image"]
    assert toxiproxy.startswith("ghcr.io/shopify/toxiproxy:") and not toxiproxy.endswith(":latest")


def test_pipeline_service_routes_the_database_through_toxiproxy():
    services = _compose()["services"]
    pipeline = services["pipeline"]
    assert pipeline["profiles"] == ["pipeline"]
    env = pipeline["environment"]
    assert "@toxiproxy:5433/" in env["PIPELINE_DATABASE_URL"]
    assert env["PREFECT_API_URL"] == "http://prefect-server:4200/api"
    assert {"db", "prefect-server", "toxiproxy", "alert-inbox"} <= set(pipeline["depends_on"])
    config = json.loads((REPO_ROOT / "docker" / "toxiproxy.json").read_text())
    assert config == [
        {"name": "postgres", "listen": "0.0.0.0:5433", "upstream": "db:5432", "enabled": True}
    ]


def test_snapshot_manifests_are_gitignored():
    assert "snapshots/" in (REPO_ROOT / ".gitignore").read_text().splitlines()
