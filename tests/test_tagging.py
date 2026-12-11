from sqlalchemy import text

from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.tagging import run_tagging
from tests.fixtures import make_can_bus, make_city_map

T0 = 1_532_402_927_000_000


def _setup(engine, dataset_root):
    (dataset_root / "maps" / "expansion").mkdir(parents=True)
    make_city_map(dataset_root / "maps" / "expansion" / "singapore-onenorth.json")
    make_can_bus(dataset_root, "scene-0001", T0, seconds=5.0, speed_mps=0.0, decel_at=None)
    tables = load_tables(dataset_root, "v1.0-mini")
    ingest(engine, tables)
    with engine.begin() as conn:
        # put the pedestrian 10 m ahead of the ego of sample-1-1 (ego at 10, 20, yaw 0)
        conn.execute(
            text("UPDATE annotations SET x = 20, y = 20 WHERE category_group = 'pedestrian'")
        )
    return tables


def _tags(engine):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT sample_token, tag, source, version, detail FROM tags ORDER BY 1, 2")
        ).all()


def test_end_to_end(engine, dataset_root):
    _setup(engine, dataset_root)
    counts = run_tagging(engine, dataset_root)
    rows = _tags(engine)
    assert ("sample-1-1", "pedestrian_in_path") in {(r[0], r[1]) for r in rows}
    assert counts["pedestrian_in_path"] == 1
    assert all(r[2] == "rules" and r[3] == "rules-v1" for r in rows)
    with engine.connect() as conn:
        can = dict(conn.execute(text("SELECT sample_token, has_can FROM ego_states")).all())
    assert can == {"sample-1-1": True, "sample-1-2": True, "sample-2-1": False, "sample-2-2": False}
    stopped = {r[0] for r in rows if r[1] == "stopped"}
    assert stopped == {"sample-1-1", "sample-1-2"}


def test_rerun_is_identical(engine, dataset_root):
    _setup(engine, dataset_root)
    run_tagging(engine, dataset_root)
    first = _tags(engine)
    run_tagging(engine, dataset_root)
    assert _tags(engine) == first


def test_ingest_after_tagging_keeps_tags(engine, dataset_root):
    tables = _setup(engine, dataset_root)
    run_tagging(engine, dataset_root)
    first = _tags(engine)
    ingest(engine, tables)
    assert _tags(engine) == first
