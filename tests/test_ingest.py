from sqlalchemy import select, text
from sqlalchemy.orm import Session

from scenario_miner.db import ADDED_COLUMNS, Base, Frame, Scene, init_db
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
    # simulate a week 1 database: drop every column added since, keep an embedding
    tables = load_tables(dataset_root, "v1.0-mini")
    ingest(engine, tables)
    with engine.begin() as c:
        c.execute(text("UPDATE frames SET embedding = array_fill(0.5, ARRAY[512])::vector"))
        for table, column, _ in ADDED_COLUMNS:
            c.execute(text(f"ALTER TABLE {table} DROP COLUMN {column}"))
    init_db(engine)
    ingest(engine, tables)
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM frames WHERE embedding IS NULL")).scalar() == 0
        q = "SELECT count(*) FROM annotations WHERE instance_token IS NULL"
        assert c.execute(text(q)).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM samples WHERE ego_yaw IS NULL")).scalar() == 0
        for table in Base.metadata.sorted_tables:
            q = "SELECT column_name FROM information_schema.columns WHERE table_name = :t"
            have = set(c.execute(text(q), {"t": table.name}).scalars())
            assert {col.name for col in table.columns} <= have, table.name


# The week 1 schema (main branch). Anything a model has beyond it must be in ADDED_COLUMNS,
# or databases created in week 1 never get that column (create_all does not alter tables).
WEEK1_COLUMNS = {
    "scenes": {"token", "name", "description", "location", "n_samples"},
    "samples": {"token", "scene_token", "timestamp", "ego_x", "ego_y", "ego_z"},
    "frames": {
        "token",
        "sample_token",
        "channel",
        "filename",
        "timestamp",
        "width",
        "height",
        "embedding",
    },
    "annotations": {"token", "sample_token", "category", "category_group"},
}


def test_added_columns_cover_every_column_since_week1():
    added = {(t, c) for t, c, _ in ADDED_COLUMNS}
    for name, week1 in WEEK1_COLUMNS.items():
        model = {col.name for col in Base.metadata.tables[name].columns}
        assert {(name, c) for c in model - week1} == {(t, c) for t, c in added if t == name}


def test_ingest_scene_filter_only_writes_those_scenes(engine, dataset_root):
    result = ingest(engine, load_tables(dataset_root, "v1.0-mini"), {"scene-0001"})
    assert result == {"scenes": 1, "samples": 2, "frames": 4, "annotations": result["annotations"]}
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name FROM scenes")).scalars().all() == ["scene-0001"]
        assert conn.execute(text("SELECT count(*) FROM samples")).scalar_one() == 2
        assert conn.execute(text("SELECT count(*) FROM frames")).scalar_one() == 4
        other = conn.execute(
            text("SELECT count(*) FROM annotations WHERE sample_token LIKE 'sample-2-%'")
        ).scalar_one()
    assert other == 0
