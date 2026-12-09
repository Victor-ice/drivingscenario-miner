import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from scenario_miner.api import create_app
from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.db import Base, Frame, make_engine
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables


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
        "timestamp", "score", "image_url", "object_counts",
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
