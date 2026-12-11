import math

import numpy as np
import pytest

from scenario_miner.geometry import to_ego, yaw_from_quaternion


def test_yaw_from_quaternion_quarter_turn():
    q = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]  # 90 degrees about z
    assert yaw_from_quaternion(q) == pytest.approx(math.pi / 2)


def test_to_ego_point_ahead_and_left():
    # ego at (10, 20) facing +y (yaw 90 deg): a point 5 m further along +y is 5 m ahead
    out = to_ego(np.array([[10.0, 25.0], [8.0, 20.0]]), 10.0, 20.0, math.pi / 2)
    assert out[0] == pytest.approx([5.0, 0.0])
    assert out[1] == pytest.approx([0.0, 2.0])  # 2 m toward -x is to the left
