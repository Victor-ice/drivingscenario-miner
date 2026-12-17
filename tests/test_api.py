import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from scenario_miner.api import create_app
from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.db import Base, Frame, Tag, make_engine
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.tags.rules import RULES


@pytest.fixture
def client(engine, dataset_root):
    ingest(engine, load_tables(dataset_root, "v1.0-mini"))
    embedder = HashEmbedder()
    index_frames(engine, embedder, dataset_root)
    return TestClient(create_app(engine, embedder, data_root=dataset_root))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_db_down():
    bad = make_engine("postgresql+psycopg://miner:miner@127.0.0.1:1/nope?connect_timeout=2")
    r = TestClient(create_app(bad, HashEmbedder())).get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable"}


def test_search_shape(client):
    r = client.get("/search", params={"q": "night"})
    assert r.status_code == 200
    hits = r.json()
    assert 0 < len(hits) <= 10
    assert set(hits[0]) == {
        "frame_token", "scene_name", "scene_description", "channel",
        "timestamp", "score", "image_url", "object_counts", "tags",
    }  # fmt: skip


@pytest.mark.parametrize(
    "params",
    [
        {"q": "x", "limit": 0},
        {"q": "x", "limit": 51},
        {"q": "x", "channel": "CAM_TOP"},
        {"q": "  "},
        {},
    ],
)
def test_search_validation(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_image_unknown_404(client):
    assert client.get("/frames/unknown/image").status_code == 404


def test_image_ok(client, engine):
    with Session(engine) as s:
        token = s.scalars(select(Frame.token)).first()
    r = client.get(f"/frames/{token}/image")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"


def test_stats(client):
    assert client.get("/stats").json() == {
        "scenes": 2, "samples": 4, "frames": 8, "annotations": 5, "frames_indexed": 8,
    }  # fmt: skip


def test_cli_ingest_missing_root(tmp_path, monkeypatch):
    missing = tmp_path / "nope"
    monkeypatch.setenv("NUSCENES_ROOT", str(missing))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli_app, ["ingest"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "nope" in result.output


def test_cli_index_missing_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NUSCENES_ROOT", str(tmp_path / "nope"))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli_app, ["index"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "nope" in result.output


def test_app_creates_schema_on_first_use(engine, monkeypatch):
    # Empty database, no tables: an app that builds its own engine must create them.
    Base.metadata.drop_all(engine)
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    get_settings.cache_clear()
    try:
        client = TestClient(create_app(embedder=HashEmbedder()))
        stats = client.get("/stats")
        search = client.get("/search", params={"q": "night"})
    finally:
        get_settings.cache_clear()
    assert stats.status_code == 200
    assert set(stats.json().values()) == {0}
    assert search.json() == []


def _add_tags(engine, rows):
    with Session(engine) as s:
        for sample, tag in rows:
            s.add(Tag(sample_token=sample, tag=tag, source="rules", version="t"))
        s.commit()


def test_unknown_tag_returns_empty(client):
    assert client.get("/search", params={"q": "car", "tags": ["nope"]}).json() == []


def test_tags_before_tagging(client):
    assert client.get("/scenarios", params={"tags": ["cyclist"]}).json() == []


def test_scenarios_needs_a_tag(client):
    assert client.get("/scenarios").status_code == 422
    assert client.get("/scenarios", params={"tags": ["a"], "limit": 201}).status_code == 422


def test_scenarios_browse_and_tags_endpoint(client, engine):
    _add_tags(engine, [("sample-1-1", "a"), ("sample-1-1", "b"), ("sample-1-2", "a")])
    hits = client.get("/scenarios", params={"tags": ["a", "b"], "channel": "CAM_FRONT"}).json()
    assert len(hits) == 1 and hits[0]["score"] is None and hits[0]["tags"] == ["a", "b"]
    counts = {t["tag"]: t["samples"] for t in client.get("/tags").json()}
    assert {k: v for k, v in counts.items() if v} == {"a": 2, "b": 1}


def test_tags_endpoint_lists_rules_without_hits(client, engine):
    _add_tags(engine, [("sample-1-1", "cyclist")])
    counts = {t["tag"]: t["samples"] for t in client.get("/tags").json()}
    assert set(counts) == set(RULES)
    assert counts["cyclist"] == 1 and counts["rain"] == 0 and counts["congestion"] == 0


def test_hit_lists_its_tags(client, engine):
    _add_tags(engine, [("sample-1-1", "b"), ("sample-1-1", "a")])
    with Session(engine) as s:
        sample_of = dict(s.execute(select(Frame.token, Frame.sample_token)).all())
    hits = client.get("/search", params={"q": "car", "limit": 8}).json()
    assert len(hits) == 8
    for h in hits:
        assert h["tags"] == (["a", "b"] if sample_of[h["frame_token"]] == "sample-1-1" else [])
    assert isinstance(hits[0]["score"], float)


def test_duplicate_tags_same_as_single(client, engine):
    _add_tags(engine, [("sample-1-1", "a"), ("sample-1-2", "a")])
    one = client.get("/search", params={"q": "car", "tags": ["a"], "limit": 8}).json()
    two = client.get("/search", params={"q": "car", "tags": ["a", "a"], "limit": 8}).json()
    assert one and one == two
    one = client.get("/scenarios", params={"tags": ["a"]}).json()
    two = client.get("/scenarios", params={"tags": ["a", "a"]}).json()
    assert one and one == two


def test_scenarios_ordered_across_scenes(client, engine):
    with Session(engine) as s:
        samples = [r[0] for r in s.execute(text("SELECT token FROM samples")).all()]
    _add_tags(engine, [(sm, "a") for sm in samples])
    hits = client.get("/scenarios", params={"tags": ["a"], "limit": 200}).json()
    assert len({h["scene_name"] for h in hits}) == 2
    keys = [(h["scene_name"], h["timestamp"]) for h in hits]
    assert keys == sorted(keys)


def test_coverage_endpoint(client):
    assert client.get("/coverage").json()["total_samples"] == 4


def test_coverage_empty_database(engine):
    client = TestClient(create_app(engine, HashEmbedder()))
    body = client.get("/coverage")
    assert body.status_code == 200
    rep = body.json()
    assert rep["total_samples"] == 0
    assert {t["tag"]: t["samples"] for t in rep["tags"]} == dict.fromkeys(RULES, 0)
    assert rep["can"] == {"with": 0, "without": 0}
    assert rep["redundancy"]["pairs"] == 0
    assert rep["redundancy"]["quantiles"] == {"p50": None, "p90": None, "p99": None}


def test_api_passes_hide_flag(client, engine):
    from tests.test_search import _make_snapshot, _tag_all

    _tag_all(engine)
    allhits = client.get("/search", params={"q": "car", "limit": 50}).json()
    marked = [h["frame_token"] for h in allhits[:4]]
    _make_snapshot(engine, 1, marked)
    on = client.get("/search", params={"q": "car", "limit": 50, "hide_near_duplicates": "true"})
    assert on.status_code == 200
    assert not {h["frame_token"] for h in on.json()} & set(marked)
    assert len(on.json()) == len(allhits) - 4
    off = client.get("/search", params={"q": "car", "limit": 50}).json()
    assert len(off) == len(allhits)
    sc = client.get(
        "/scenarios", params={"tags": "a", "limit": 200, "hide_near_duplicates": "true"}
    ).json()
    assert len(sc) == len(allhits) - 4 and not {h["frame_token"] for h in sc} & set(marked)
    assert len(client.get("/scenarios", params={"tags": "a", "limit": 200}).json()) == len(allhits)
    snap = client.get("/coverage").json()["snapshot"]
    assert snap["version"] == 1 and snap["near_duplicates"] == 4
    assert snap["near_dup_cutoff"] == 0.95  # the snapshot's stored cut-off, not the constant
