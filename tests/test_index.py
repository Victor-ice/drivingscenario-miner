import os

import numpy as np
from PIL import Image
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.db import EmbeddingCache, Frame
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import IndexResult, index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables


def _setup(engine, dataset_root):
    ingest(engine, load_tables(dataset_root, "v1.0-mini"))


def _frames(engine) -> list[Frame]:
    with Session(engine) as session:
        return list(session.scalars(select(Frame).order_by(Frame.token)))


def test_index_fills_all(engine, dataset_root):
    _setup(engine, dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root, batch_size=3).total == 8
    frames = _frames(engine)
    assert all(f.embedding is not None for f in frames)
    norms = [np.linalg.norm(f.embedding) for f in frames]
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_index_only_missing(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root).total == 0


def test_reindex(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root, reindex=True).total == 8


def test_index_skips_missing_image(engine, dataset_root, caplog):
    _setup(engine, dataset_root)
    victim = _frames(engine)[0]
    (dataset_root / victim.filename).unlink()
    assert index_frames(engine, HashEmbedder(), dataset_root, batch_size=4).total == 7
    frames = {f.token: f for f in _frames(engine)}
    assert frames[victim.token].embedding is None
    assert sum(f.embedding is not None for f in frames.values()) == 7
    assert victim.filename in caplog.text


def _clear_embeddings(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE frames SET embedding = NULL"))


def _vectors(engine) -> dict[str, np.ndarray]:
    return {f.token: np.array(f.embedding) for f in _frames(engine)}


def test_index_result_total():
    assert IndexResult(computed=2, cached=3).total == 5


def test_second_index_after_clearing_embeddings_is_all_cache_hits(engine, dataset_root):
    _setup(engine, dataset_root)
    first = index_frames(engine, HashEmbedder(), dataset_root)
    assert (first.computed, first.cached) == (8, 0)
    before = _vectors(engine)
    _clear_embeddings(engine)
    second = index_frames(engine, HashEmbedder(), dataset_root)
    assert (second.computed, second.cached) == (0, 8)
    after = _vectors(engine)
    assert after.keys() == before.keys()
    assert all(np.allclose(before[t], after[t], atol=1e-6) for t in before)


def test_changed_image_bytes_miss_cache(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    victim = _frames(engine)[0]
    Image.new("RGB", (16, 16), (1, 2, 3)).save(dataset_root / victim.filename, "JPEG")
    _clear_embeddings(engine)
    result = index_frames(engine, HashEmbedder(), dataset_root)
    assert (result.computed, result.cached) == (1, 7)


def test_different_embedder_identity_misses_cache(engine, dataset_root):
    class OtherHash(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.identity = "hash-other"

    _setup(engine, dataset_root)
    assert HashEmbedder().identity == "hash-512"
    index_frames(engine, HashEmbedder(), dataset_root)
    _clear_embeddings(engine)
    result = index_frames(engine, OtherHash(), dataset_root)
    assert (result.computed, result.cached) == (8, 0)


def test_use_cache_false_computes_everything_and_still_fills_cache(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM embedding_cache"))
    _clear_embeddings(engine)
    result = index_frames(engine, HashEmbedder(), dataset_root, use_cache=False)
    assert (result.computed, result.cached) == (8, 0)
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(EmbeddingCache)) == 8
    # Even with a full cache, use_cache=False must recompute.
    again = index_frames(engine, HashEmbedder(), dataset_root, reindex=True, use_cache=False)
    assert (again.computed, again.cached) == (8, 0)


def test_cli_index_prints_cache_split(engine, dataset_root, monkeypatch):
    _setup(engine, dataset_root)
    monkeypatch.setenv("NUSCENES_ROOT", str(dataset_root))
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setenv("EMBEDDER", "hash")
    get_settings.cache_clear()
    try:
        first = CliRunner().invoke(cli_app, ["index"])
        _clear_embeddings(engine)
        second = CliRunner().invoke(cli_app, ["index"])
    finally:
        get_settings.cache_clear()
    assert "embeddings: 8 (0 from cache, 8 computed)" in first.output
    assert "embeddings: 8 (8 from cache, 0 computed)" in second.output
