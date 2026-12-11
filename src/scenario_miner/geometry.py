"""Small geometry helpers: quaternion heading and global -> ego-frame transform."""

import math
from collections.abc import Sequence

import numpy as np


def yaw_from_quaternion(q: Sequence[float]) -> float:
    """Heading (radians, about +z) from a nuScenes quaternion [w, x, y, z]."""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_ego(xy: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
    """Global (N, 2) points -> ego frame (x forward, y left)."""
    d = np.asarray(xy, dtype=float) - np.array([ego_x, ego_y])
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    return np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
