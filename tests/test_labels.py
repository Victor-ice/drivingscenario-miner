import os

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.db import TrainingFrame
from scenario_miner.labels import (
    CLASSES,
    LABEL_VERSION,
    CanSeries,
    current_state,
    label_training_frames,
    next_move,
    training_class,
)
from scenario_miner.training_frames import load_front_frame_rows, sync_training_frames
from tests.fixtures import (
    FIRST_SAMPLE_US,
    SCENE_NAMES,
    add_front_sweeps,
    add_maps_and_can,
    make_can_bus,
    make_dataset,
)

T = 10_000_000  # the frame time used by the synthetic series (us)
S = 1_000_000


def series(points):
    """points: (seconds after T, speed m/s, yaw rad/s)."""
    return CanSeries(
        times=[T + int(s * S) for s, _, _ in points],
        speed=[v for _, v, _ in points],
        yaw=[y for _, _, y in points],
    )


def steady(speed, yaw=0.0):
    return series([(k * 0.5, speed, yaw) for k in range(5)])


def test_constants():
    assert LABEL_VERSION == "next-move-v1"
    assert CLASSES == ("keep_going", "slow_down", "stop", "turn_left", "turn_right")


def test_training_class_merges_turns():
    assert training_class("turn_left") == training_class("turn_right") == "turn"
    assert [training_class(c) for c in ("keep_going", "slow_down", "stop")] == [
        "keep_going",
        "slow_down",
        "stop",
    ]


def test_keep_going():
    assert next_move(steady(8.0), T) == "keep_going"


def test_stop():
    s = series([(0, 8, 0), (0.5, 6, 0), (1.0, 3, 0), (1.5, 0, 0), (2.0, 0, 0)])
    assert next_move(s, T) == "stop"


def test_slow_down():
    s = series([(0, 8, 0), (0.5, 7.5, 0), (1.0, 7, 0), (1.5, 6.5, 0), (2.0, 6, 0)])
    assert next_move(s, T) == "slow_down"


def test_small_drop_is_keep_going():
    s = series([(0, 8, 0), (0.5, 7.8, 0), (1.0, 7.6, 0), (1.5, 7.2, 0)])
    assert next_move(s, T) == "keep_going"


def test_turn_left_and_right():
    assert next_move(steady(5.0, 0.2), T) == "turn_left"
    assert next_move(steady(5.0, -0.2), T) == "turn_right"


def test_yaw_with_low_speed_is_not_a_turn():
    assert next_move(steady(0.5, 0.2), T) == "keep_going"


def test_stop_wins_over_turn():
    s = series([(0, 5, 0.2), (0.5, 4, 0.2), (1.0, 2, 0.2), (1.5, 0, 0.2)])
    assert next_move(s, T) == "stop"


def test_turn_wins_over_slow_down():
    s = series([(0, 8, 0.2), (0.5, 7.5, 0.2), (1.0, 7, 0.2), (1.5, 6, 0.2)])
    assert next_move(s, T) == "turn_left"


def test_gap_in_window_gives_none():
    s = series([(0, 8, 0), (0.4, 8, 0), (1.2, 8, 0)])
    assert next_move(s, T) is None


def test_jitter_gap_does_not_drop_the_window():
    s = series([(0, 8, 0), (0.505, 8, 0), (1.01, 8, 0), (1.515, 8, 0)])
    assert next_move(s, T) == "keep_going"


def test_gap_of_0_74_s_is_kept():
    s = series([(0, 8, 0), (0.74, 8, 0), (1.48, 8, 0)])
    assert next_move(s, T) == "keep_going"


def test_no_message_near_t_gives_none():
    s = series([(0.6, 8, 0), (1.1, 8, 0), (1.6, 8, 0)])
    assert next_move(s, T) is None
    assert current_state(s, T) is None


def test_no_message_near_end_gives_none():
    s = series([(0, 8, 0), (0.5, 8, 0), (0.9, 8, 0)])
    assert next_move(s, T) is None


def test_current_state_uses_nearest_message():
    s = series([(0, 8, 0.1), (0.5, 6, 0.3)])
    assert current_state(s, T + 100_000) == (8, 0.1)
    assert current_state(s, T + 400_000) == (6, 0.3)


# --- the database step -------------------------------------------------------------------------


def _frames(engine):
    with Session(engine) as session:
        return list(session.scalars(select(TrainingFrame).order_by(TrainingFrame.token)))


def _setup(engine, tmp_path):
    root = make_dataset(tmp_path)
    add_maps_and_can(root)
    add_front_sweeps(root, per_scene=8)
    rows = load_front_frame_rows(root, "v1.0-mini", set(SCENE_NAMES))
    sync_training_frames(engine, rows)
    return root, rows


def test_label_training_frames_labels_and_stores_state(engine, tmp_path):
    root, rows = _setup(engine, tmp_path)
    summary = label_training_frames(engine, root / "can_bus")
    assert summary.dropped == {name: 0 for name in SCENE_NAMES}
    # scene 1 stands still the whole time, scene 2 is already braking by the later frames
    assert set(summary.per_scene[SCENE_NAMES[0]]) == {"stop"}
    assert sum(summary.per_scene[SCENE_NAMES[1]].values()) == sum(
        r.scene_name == SCENE_NAMES[1] for r in rows
    )
    for f in _frames(engine):
        assert f.label in CLASSES and f.label_version == LABEL_VERSION
        assert f.speed_mps is not None and f.yaw_rate is not None
    still = [f for f in _frames(engine) if f.scene_name == SCENE_NAMES[0]]
    assert all(f.speed_mps == 0.0 for f in still)


def test_label_training_frames_counts_dropped_per_scene(engine, tmp_path):
    root, rows = _setup(engine, tmp_path)
    # scene 2's CAN stops after 1.5 s: frames whose window runs past it have no label
    make_can_bus(root, SCENE_NAMES[1], FIRST_SAMPLE_US, 1.5, speed_mps=8.0, decel_at=None)
    (root / "can_bus" / f"{SCENE_NAMES[0]}_vehicle_monitor.json").unlink()  # scene 1: no CAN
    summary = label_training_frames(engine, root / "can_bus")
    n1 = sum(r.scene_name == SCENE_NAMES[0] for r in rows)
    n2 = sum(r.scene_name == SCENE_NAMES[1] for r in rows)
    assert summary.dropped[SCENE_NAMES[0]] == n1
    assert sum(summary.per_scene[SCENE_NAMES[0]].values()) == 0
    late = [
        r
        for r in rows
        if r.scene_name == SCENE_NAMES[1] and r.timestamp > FIRST_SAMPLE_US + 500_000
    ]
    assert late and summary.dropped[SCENE_NAMES[1]] == len(late)
    assert sum(summary.per_scene[SCENE_NAMES[1]].values()) == n2 - len(late)
    unlabelled = [f for f in _frames(engine) if f.label is None]
    assert len(unlabelled) == n1 + len(late)
    assert all(f.label_version is None and f.speed_mps is None for f in unlabelled)


def test_relabelling_clears_stale_labels(engine, tmp_path):
    root, rows = _setup(engine, tmp_path)
    label_training_frames(engine, root / "can_bus")
    (root / "can_bus" / f"{SCENE_NAMES[0]}_vehicle_monitor.json").unlink()
    summary = label_training_frames(engine, root / "can_bus")
    assert summary.dropped[SCENE_NAMES[0]] == sum(r.scene_name == SCENE_NAMES[0] for r in rows)
    assert all(f.label is None for f in _frames(engine) if f.scene_name == SCENE_NAMES[0])


# --- the CLI guards ------------------------------------------------------------------------------


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    root = make_dataset(tmp_path / "nuscenes")
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setenv("NUSCENES_VERSION", "v1.0-mini")
    monkeypatch.setenv("NUSCENES_ROOT", str(root))


def _invoke(*args):
    get_settings.cache_clear()
    try:
        return CliRunner().invoke(cli_app, list(args))
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("command", ["embed-training-frames", "label-report"])
def test_cli_without_ingested_scenes_exits_with_a_clear_error(engine, cli_env, command):
    result = _invoke(command)
    assert result.exit_code == 1
    assert "no scenes ingested" in result.output
    assert "scenario-miner demo" in result.output


def test_label_report_without_training_frames_says_so(engine, cli_env, tmp_path):
    from scenario_miner.ingest import ingest
    from scenario_miner.nuscenes import load_tables

    ingest(engine, load_tables(get_settings().nuscenes_root, "v1.0-mini"))
    result = _invoke("label-report")
    assert result.exit_code == 1
    assert "embed-training-frames" in result.output


def test_label_report_prints_counts(engine, cli_env):
    from scenario_miner.ingest import ingest
    from scenario_miner.nuscenes import load_tables

    root = get_settings().nuscenes_root
    add_maps_and_can(root)
    add_front_sweeps(root, per_scene=4)
    ingest(engine, load_tables(root, "v1.0-mini"))
    sync_training_frames(engine, load_front_frame_rows(root, "v1.0-mini", set(SCENE_NAMES)))
    result = _invoke("label-report")
    assert result.exit_code == 0, result.output
    assert SCENE_NAMES[0] in result.output and "total" in result.output
    assert "dropped" in result.output
    assert "training classes: " in result.output and " turn " in result.output
