from sqlalchemy import select, text
from sqlalchemy.orm import Session

from scenario_miner.db import Frame, Scene
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables

EXPECTED = {"scenes": 2, "samples": 4, "frames": 8, "annotations": 5}


def _counts(engine) -> dict[str, int]:
    with engine.connect() as conn:
        return {t: conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one() for t in EXPECTED}


def test_ingest_counts(engine, dataset_root):
    result = ingest(engine, load_tables(dataset_root, "v1.0-mini"))
    assert result == EXPECTED
    assert _counts(engine) == EXPECTED


def test_ingest_keeps_existing_embeddings(engine, dataset_root):
    tables = load_tables(dataset_root, "v1.0-mini")
    ingest(engine, tables)
    with Session(engine) as session:
        frame = session.scalars(select(Frame).order_by(Frame.token)).first()
        token = frame.token
        frame.embedding = [0.5] * 512
        session.commit()

    ingest(engine, tables)

    with Session(engine) as session:
        assert session.get(Frame, token).embedding is not None


def test_ingest_updates_changed_rows(engine, dataset_root):
    tables = load_tables(dataset_root, "v1.0-mini")
    ingest(engine, tables)

    scene = tables.scenes[0]
    scene.description = "edited after first ingest"
    ingest(engine, tables)

    with Session(engine) as session:
        assert session.get(Scene, scene.token).description == "edited after first ingest"
    assert _counts(engine) == EXPECTED


def test_ingest_is_idempotent(engine, dataset_root):
    tables = load_tables(dataset_root, "v1.0-mini")
    first = ingest(engine, tables)
    second = ingest(engine, tables)
    assert first == second == EXPECTED
    assert _counts(engine) == EXPECTED
