import json

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from scenario_miner.db import TrainingFrame
from scenario_miner.embedder import HashEmbedder
from scenario_miner.training_frames import (
    embed_training_frames,
    load_front_frame_rows,
    sync_training_frames,
)
from tests.fixtures import SCENE_NAMES, add_front_sweeps, make_dataset


def _rows(root):
    return load_front_frame_rows(root, "v1.0-mini", set(SCENE_NAMES))


def test_load_front_frame_rows_includes_keyframes_and_sweeps(tmp_path):
    root = make_dataset(tmp_path)
    add_front_sweeps(root, per_scene=8)
    rows = _rows(root)
    assert {r.scene_name for r in rows} == set(SCENE_NAMES)
    assert all("CAM_FRONT" in r.filename for r in rows)
    assert sum(not r.is_key_frame for r in rows) == 8 * 2 + 1
    assert sum(r.is_key_frame for r in rows) == 4


def test_scene_filter(tmp_path):
    root = make_dataset(tmp_path)
    rows = load_front_frame_rows(root, "v1.0-mini", {"scene-0002"})
    assert {r.scene_name for r in rows} == {"scene-0002"}


def test_nearest_sample_token_is_closest_keyframe_of_same_scene(tmp_path):
    root = make_dataset(tmp_path)
    add_front_sweeps(root, per_scene=8)
    table_dir = root / "v1.0-mini"
    scenes = {s["token"]: s["name"] for s in json.loads((table_dir / "scene.json").read_text())}
    samples = {
        s["token"]: (scenes[s["scene_token"]], s["timestamp"])
        for s in json.loads((table_dir / "sample.json").read_text())
    }
    for row in _rows(root):
        scene, ts = samples[row.nearest_sample_token]
        assert scene == row.scene_name
        best = min(abs(row.timestamp - t) for n, t in samples.values() if n == row.scene_name)
        assert abs(row.timestamp - ts) == best


def test_embed_training_frames_uses_cache_on_second_database(engine, tmp_path):
    root = make_dataset(tmp_path)
    add_front_sweeps(root, per_scene=8)
    rows = _rows(root)
    sync_training_frames(engine, rows)
    first = embed_training_frames(engine, HashEmbedder(), root)
    assert (first.computed, first.cached) == (len(rows), 0)
    with engine.begin() as conn:
        conn.execute(text("UPDATE training_frames SET embedding = NULL"))
    second = embed_training_frames(engine, HashEmbedder(), root)
    assert (second.computed, second.cached) == (0, len(rows))
    with Session(engine) as session:
        assert session.scalar(
            select(func.count()).where(TrainingFrame.embedding.is_not(None))
        ) == len(rows)


def test_sync_keeps_existing_embeddings(engine, tmp_path):
    root = make_dataset(tmp_path)
    add_front_sweeps(root, per_scene=2)
    rows = _rows(root)
    assert sync_training_frames(engine, rows) == len(rows)
    embed_training_frames(engine, HashEmbedder(), root)
    with engine.begin() as conn:
        conn.execute(text("UPDATE training_frames SET label = 'stop', label_version = 'v'"))
    assert sync_training_frames(engine, rows) == len(rows)
    with Session(engine) as session:
        frames = list(session.scalars(select(TrainingFrame)))
    assert len(frames) == len(rows)
    assert all(f.embedding is not None and f.label == "stop" for f in frames)
