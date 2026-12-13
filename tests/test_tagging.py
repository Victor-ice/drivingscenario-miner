import logging
import math

from sqlalchemy import text
from typer.testing import CliRunner

from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.tagging import pending_tag_scenes, run_tagging
from scenario_miner.tags.context import build_contexts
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
    assert all(r[2] == "rules" and r[3] == "rules-v2" for r in rows)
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


def test_rows_from_an_older_rules_version_are_replaced(engine, dataset_root):
    _setup(engine, dataset_root)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO tags (sample_token, tag, source, version, detail) VALUES"
                " ('sample-2-1', 'rain', 'rules', 'rules-v1', '{}'),"
                " ('sample-1-1', 'pedestrian_in_path', 'rules', 'rules-v1', '{}')"
            )
        )
    run_tagging(engine, dataset_root)
    rows = _tags(engine)
    assert {r[3] for r in rows} == {"rules-v2"}
    assert ("sample-2-1", "rain") not in {(r[0], r[1]) for r in rows}
    assert sum(r[0] == "sample-1-1" and r[1] == "pedestrian_in_path" for r in rows) == 1


def test_ingest_after_tagging_keeps_tags(engine, dataset_root):
    tables = _setup(engine, dataset_root)
    run_tagging(engine, dataset_root)
    first = _tags(engine)
    ingest(engine, tables)
    assert _tags(engine) == first


def _add_pedestrian(engine, sample_token, x, y):
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO annotations (token, sample_token, category, category_group,"
                " instance_token, x, y, z, attributes) VALUES ('ann-extra', :s,"
                " 'human.pedestrian.adult', 'pedestrian', 'inst-extra', :x, :y, 0, '{}')"
            ),
            {"s": sample_token, "x": x, "y": y},
        )


def test_scene_without_can_or_map_still_gets_box_tags(engine, dataset_root):
    _setup(engine, dataset_root)
    _add_pedestrian(engine, "sample-2-1", 40.0, 40.0)  # ego at (30, 40): 10 m ahead
    run_tagging(engine, dataset_root)
    by_sample: dict[str, set[str]] = {}
    for token, tag, *_ in _tags(engine):
        by_sample.setdefault(token, set()).add(tag)
    assert "pedestrian_in_path" in by_sample["sample-2-1"]
    scene2 = by_sample["sample-2-1"] | by_sample.get("sample-2-2", set())
    assert not scene2 & {"stopped", "hard_braking", "turning_left", "turning_right"}
    assert not scene2 & {"at_intersection", "pedestrian_on_crosswalk"}  # no map for boston


def test_non_zero_ego_yaw_puts_left_box_at_positive_y(engine, dataset_root):
    _setup(engine, dataset_root)
    with engine.begin() as conn:
        # ego at (10, 20) now faces +y, so its left is -x
        conn.execute(
            text("UPDATE samples SET ego_yaw = :y WHERE token = 'sample-1-1'"), {"y": math.pi / 2}
        )
        conn.execute(
            text("UPDATE annotations SET x = 5, y = 20 WHERE category_group = 'pedestrian'")
        )
    ctx = next(c for c in build_contexts(engine, dataset_root) if c.sample_token == "sample-1-1")
    box = next(b for b in ctx.boxes if b.group == "pedestrian")
    assert abs(box.x) < 1e-6 and abs(box.y - 5.0) < 1e-6


def test_null_ego_yaw_gives_no_boxes_and_a_warning(engine, dataset_root, caplog):
    _setup(engine, dataset_root)
    with engine.begin() as conn:
        conn.execute(text("UPDATE samples SET ego_yaw = NULL WHERE token = 'sample-1-1'"))
    with caplog.at_level(logging.WARNING):
        run_tagging(engine, dataset_root)
    assert "1 samples have no ego heading" in caplog.text
    assert ("sample-1-1", "pedestrian_in_path") not in {(r[0], r[1]) for r in _tags(engine)}
    ctx = next(c for c in build_contexts(engine, dataset_root) if c.sample_token == "sample-1-1")
    assert ctx.boxes == []


def test_past_window(engine, dataset_root):
    _setup(engine, dataset_root)
    t12 = T0 + 1_000_000  # timestamp of sample-1-2
    with engine.begin() as conn:
        for token, ts in (("old-out", t12 - 3_500_000), ("old-edge", t12 - 3_000_000)):
            conn.execute(
                text(
                    "INSERT INTO samples (token, scene_token, timestamp, ego_x, ego_y, ego_z,"
                    " ego_yaw) VALUES (:t, 'scene-tok-1', :ts, 0, 0, 0, 0)"
                ),
                {"t": token, "ts": ts},
            )
    ctxs = {c.sample_token: c for c in build_contexts(engine, dataset_root)}
    assert [p.sample_token for p in ctxs["sample-1-2"].past] == ["old-edge", "sample-1-1"]
    assert ctxs["old-out"].past == []
    assert all(p.scene_name == c.scene_name for c in ctxs.values() for p in c.past)
    assert ctxs["sample-2-2"].past == [ctxs["sample-2-1"]]


def test_cli_tag_missing_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NUSCENES_ROOT", str(tmp_path / "nope"))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli_app, ["tag"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "nope" in result.output


def test_frame_similarity(engine, dataset_root):
    _setup(engine, dataset_root)
    with engine.begin() as conn:
        # distinct directions per frame so cosines differ
        conn.execute(
            text(
                "UPDATE frames SET embedding = (SELECT array_agg(CASE WHEN g = 1 + (length(token)"
                " + ascii(right(token, 1))) % 5 THEN 1.0 ELSE 0.1 END) FROM generate_series(1, 512)"
                " AS g)::vector"
            )
        )
        conn.execute(
            text("UPDATE frames SET embedding = NULL WHERE token = 'sd-sample-2-2-CAM_BACK'")
        )
    run_tagging(engine, dataset_root)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT frame_token, prev_frame_token, cosine FROM frame_similarity ORDER BY 1")
        ).all()
        n_second = conn.execute(
            text(
                "SELECT count(*) FROM frames WHERE embedding IS NOT NULL"
                " AND sample_token IN ('sample-1-2', 'sample-2-2')"
            )
        ).scalar()
    assert len(rows) == n_second > 0
    assert all(-1.0 <= r[2] <= 1.0 for r in rows)
    assert ("sd-sample-1-2-CAM_FRONT", "sd-sample-1-1-CAM_FRONT") in {(r[0], r[1]) for r in rows}
    assert all("sample-2-2-CAM_BACK" not in r[0] for r in rows)


def test_front_brightness_in_context(engine, dataset_root):
    _setup(engine, dataset_root)
    ctxs = build_contexts(engine, dataset_root)
    assert all(c.front_brightness is not None and 0 <= c.front_brightness <= 255 for c in ctxs)


def _snapshot(engine):
    with engine.connect() as conn:
        tags = conn.execute(text("SELECT sample_token, tag, detail FROM tags ORDER BY 1, 2")).all()
        sims = conn.execute(
            text("SELECT frame_token, prev_frame_token, cosine FROM frame_similarity ORDER BY 1")
        ).all()
        egos = conn.execute(text("SELECT sample_token FROM ego_states ORDER BY 1")).scalars().all()
    return tags, sims, egos


def _embed_all(engine):
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE frames SET embedding = (SELECT array_agg(CASE WHEN g = 1 + (length(token)"
                " + ascii(right(token, 1))) % 5 THEN 1.0 ELSE 0.1 END) FROM generate_series(1, 512)"
                " AS g)::vector"
            )
        )


def test_per_scene_tagging_equals_full_tagging(engine, dataset_root):
    _setup(engine, dataset_root)
    _embed_all(engine)
    run_tagging(engine, dataset_root)
    full = _snapshot(engine)
    assert full[1] and full[0]
    with engine.begin() as conn:
        for t in ("tags", "frame_similarity", "ego_states"):
            conn.execute(text(f"DELETE FROM {t}"))
    run_tagging(engine, dataset_root, {"scene-0001"})
    run_tagging(engine, dataset_root, {"scene-0002"})
    assert _snapshot(engine) == full


def test_filtered_tagging_leaves_other_scenes_untouched(engine, dataset_root):
    _setup(engine, dataset_root)
    _embed_all(engine)
    run_tagging(engine, dataset_root)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO tags (sample_token, tag, source, version, detail) VALUES"
                " ('sample-2-1', 'marker', 'rules', 'rules-v2', '{}')"
            )
        )
        conn.execute(text("DELETE FROM tags WHERE sample_token = 'sample-1-1'"))
    sims_before = _snapshot(engine)[1]
    run_tagging(engine, dataset_root, {"scene-0001"})
    rows = _tags(engine)
    assert ("sample-2-1", "marker") in {(r[0], r[1]) for r in rows}
    assert ("sample-1-1", "pedestrian_in_path") in {(r[0], r[1]) for r in rows}
    assert _snapshot(engine)[1] == sims_before


def test_pending_tag_scenes_clears_after_tagging_even_with_zero_tags(engine, dataset_root):
    _setup(engine, dataset_root)
    both = {"scene-0001", "scene-0002"}
    assert pending_tag_scenes(engine, both) == both
    run_tagging(engine, dataset_root, {"scene-0002"})
    assert pending_tag_scenes(engine, both) == {"scene-0001"}
    run_tagging(engine, dataset_root, {"scene-0001"})
    assert pending_tag_scenes(engine, both) == set()
    with engine.begin() as conn:
        conn.execute(text("UPDATE processed_steps SET version = 'rules-v1'"))
    assert pending_tag_scenes(engine, both) == both


def test_retagging_a_scene_does_not_duplicate_rows(engine, dataset_root):
    _setup(engine, dataset_root)
    _embed_all(engine)
    run_tagging(engine, dataset_root, {"scene-0001"})
    first = _snapshot(engine)
    run_tagging(engine, dataset_root, {"scene-0001"})
    assert _snapshot(engine) == first
    with engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM processed_steps")).scalar_one()
    assert n == 1
