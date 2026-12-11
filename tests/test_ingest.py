from sqlalchemy import select, text
from sqlalchemy.orm import Session

from scenario_miner.db import Frame, Scene, init_db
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


def test_init_db_upgrades_week1_schema_in_place(engine, dataset_root):
    # simulate a week 1 database: drop the new columns, keep an embedding
    tables = load_tables(dataset_root, "v1.0-mini")
    ingest(engine, tables)
    with engine.begin() as c:
        c.execute(text("UPDATE frames SET embedding = array_fill(0.5, ARRAY[512])::vector"))
        c.execute(
            text("ALTER TABLE annotations DROP COLUMN instance_token, DROP COLUMN attributes")
        )
        c.execute(text("ALTER TABLE samples DROP COLUMN ego_yaw"))
    init_db(engine)
    ingest(engine, tables)
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM frames WHERE embedding IS NULL")).scalar() == 0
        q = "SELECT count(*) FROM annotations WHERE instance_token IS NULL"
        assert c.execute(text(q)).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM samples WHERE ego_yaw IS NULL")).scalar() == 0
