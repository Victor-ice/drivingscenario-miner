import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from scenario_miner.db import Frame
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables


def _setup(engine, dataset_root):
    ingest(engine, load_tables(dataset_root, "v1.0-mini"))


def _frames(engine) -> list[Frame]:
    with Session(engine) as session:
        return list(session.scalars(select(Frame).order_by(Frame.token)))


def test_index_fills_all(engine, dataset_root):
    _setup(engine, dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root, batch_size=3) == 8
    frames = _frames(engine)
    assert all(f.embedding is not None for f in frames)
    norms = [np.linalg.norm(f.embedding) for f in frames]
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_index_only_missing(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root) == 0


def test_reindex(engine, dataset_root):
    _setup(engine, dataset_root)
    index_frames(engine, HashEmbedder(), dataset_root)
    assert index_frames(engine, HashEmbedder(), dataset_root, reindex=True) == 8


def test_index_skips_missing_image(engine, dataset_root, caplog):
    _setup(engine, dataset_root)
    victim = _frames(engine)[0]
    (dataset_root / victim.filename).unlink()
    assert index_frames(engine, HashEmbedder(), dataset_root, batch_size=4) == 7
    frames = {f.token: f for f in _frames(engine)}
    assert frames[victim.token].embedding is None
    assert sum(f.embedding is not None for f in frames.values()) == 7
    assert victim.filename in caplog.text
