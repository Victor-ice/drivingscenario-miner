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
