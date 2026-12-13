"""Idempotent upsert of nuScenes tables into PostgreSQL."""

from dataclasses import asdict

from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert

from scenario_miner.db import Annotation, Frame, Sample, Scene
from scenario_miner.nuscenes import NuScenesTables


def _upsert(conn, model, rows: list) -> int:
    if not rows:
        return 0
    stmt = insert(model)
    # Update every column except the key and the (separately computed) embedding.
    update_cols = [c.name for c in model.__table__.columns if c.name not in ("token", "embedding")]
    stmt = stmt.on_conflict_do_update(
        index_elements=["token"], set_={c: stmt.excluded[c] for c in update_cols}
    )
    conn.execute(stmt, [asdict(r) for r in rows])
    return len(rows)


def ingest(
    engine: Engine, tables: NuScenesTables, scene_names: set[str] | None = None
) -> dict[str, int]:
    """Upsert tables in FK order within one transaction; return row counts.

    With scene_names, only those scenes and their samples, frames and annotations are written.
    """
    scenes, samples, frames, annotations = (
        tables.scenes,
        tables.samples,
        tables.frames,
        tables.annotations,
    )
    if scene_names is not None:
        scenes = [s for s in scenes if s.name in scene_names]
        scene_tokens = {s.token for s in scenes}
        samples = [s for s in samples if s.scene_token in scene_tokens]
        sample_tokens = {s.token for s in samples}
        frames = [f for f in frames if f.sample_token in sample_tokens]
        annotations = [a for a in annotations if a.sample_token in sample_tokens]
    with engine.begin() as conn:
        return {
            "scenes": _upsert(conn, Scene, scenes),
            "samples": _upsert(conn, Sample, samples),
            "frames": _upsert(conn, Frame, frames),
            "annotations": _upsert(conn, Annotation, annotations),
        }
