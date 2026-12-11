import math
from pathlib import Path

import pytest

from scenario_miner.can_bus import compute_ego_states
from tests.fixtures import make_can_bus

T0 = 1_532_402_927_000_000


@pytest.fixture
def can_root(tmp_path: Path) -> Path:
    make_can_bus(tmp_path, "scene-0001", T0, seconds=6.0, speed_mps=10.0, decel_at=2.0)
    return tmp_path / "can_bus"


def test_speed_and_alignment(can_root):
    s = compute_ego_states(can_root, "scene-0001", [("s1", T0 + 1_000_000)])[0]
    assert s.has_can and s.speed_mps == pytest.approx(10.0, abs=0.1)


def test_hard_decel_window(can_root):
    s = compute_ego_states(can_root, "scene-0001", [("s2", T0 + 2_200_000)])[0]
    assert s.long_accel_min <= -3.9 and s.brake_pressed


def test_missing_scene_has_no_can(can_root):
    s = compute_ego_states(can_root, "scene-9999", [("x", T0)])[0]
    assert not s.has_can and s.speed_mps is None


def test_sample_outside_can_time_range(can_root):
    late = compute_ego_states(can_root, "scene-0001", [("late", T0 + 999_000_000)])[0]
    assert not late.has_can


def test_order_preserved_and_no_brake_before_decel(can_root):
    out = compute_ego_states(can_root, "scene-0001", [("a", T0 + 500_000), ("b", T0 + 1_000_000)])
    assert [s.sample_token for s in out] == ["a", "b"]
    assert out[0].brake_pressed is False and out[0].yaw_rate == 0.0


def _states(tmp_path, ts_offsets, **kw):
    make_can_bus(tmp_path, "scene-0001", T0, seconds=6.0, speed_mps=10.0, decel_at=2.0, **kw)
    samples = [(f"s{i}", T0 + o) for i, o in enumerate(ts_offsets)]
    return compute_ego_states(tmp_path / "can_bus", "scene-0001", samples)


def test_yaw_rate_converted_to_rad_left_positive(tmp_path):
    left = _states(tmp_path / "l", [1_000_000], yaw_rate_dps=30.0)[0]
    right = _states(tmp_path / "r", [1_000_000], yaw_rate_dps=-30.0)[0]
    assert left.yaw_rate == pytest.approx(math.radians(30.0))
    assert right.yaw_rate == pytest.approx(-math.radians(30.0))


def test_left_and_right_signals_are_distinct(tmp_path):
    left = _states(tmp_path / "l", [1_000_000], left_signal=1)[0]
    right = _states(tmp_path / "r", [1_000_000], right_signal=1)[0]
    assert left.left_signal is True and left.right_signal is False
    assert right.right_signal is True and right.left_signal is False


def test_accel_window_edges(tmp_path):
    before, outside = _states(tmp_path, [1_600_000, 1_400_000])  # braking starts at 2.0 s
    assert before.long_accel_min <= -3.9  # window reaches 2.1 s
    assert outside.long_accel_min == pytest.approx(0.0)  # window ends at 1.9 s


def test_gap_boundary(tmp_path):
    inside, outside = _states(tmp_path, [6_490_000, 6_510_000])  # last message at 6.0 s
    assert inside.has_can and not outside.has_can


def test_missing_veh_info_keeps_has_can(tmp_path):
    make_can_bus(tmp_path, "scene-0001", T0, seconds=6.0, speed_mps=10.0, decel_at=2.0)
    (tmp_path / "can_bus" / "scene-0001_zoe_veh_info.json").unlink()
    s = compute_ego_states(tmp_path / "can_bus", "scene-0001", [("a", T0 + 1_000_000)])[0]
    assert s.has_can and s.long_accel_min is None and s.speed_mps == pytest.approx(10.0, abs=0.1)
