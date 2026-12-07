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
    update_cols = [
        c.name for c in model.__table__.columns if c.name not in ("token", "embedding")
    ]
    stmt = stmt.on_conflict_do_update(
        index_elements=["token"], set_={c: stmt.excluded[c] for c in update_cols}
    )
    conn.execute(stmt, [asdict(r) for r in rows])
    return len(rows)


def ingest(engine: Engine, tables: NuScenesTables) -> dict[str, int]:
    """Upsert all tables in FK order within one transaction; return row counts."""
    with engine.begin() as conn:
        return {
            "scenes": _upsert(conn, Scene, tables.scenes),
            "samples": _upsert(conn, Sample, tables.samples),
            "frames": _upsert(conn, Frame, tables.frames),
            "annotations": _upsert(conn, Annotation, tables.annotations),
        }
