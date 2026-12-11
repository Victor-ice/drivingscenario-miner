"""Align CAN bus signals (vehicle_monitor, zoe_veh_info) to nuScenes samples.

Units verified on the real data (see the Task 3 report):
- vehicle_speed is km/h; yaw_rate is deg/s, left (counter-clockwise) positive;
- longitudinal_accel is m/s^2, negative while slowing down;
- brake is 0 when released and > 0 while the pedal is pressed (brake_switch lags it).
"""

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path

MAX_GAP_US = 500_000  # a sample further than this from any vehicle_monitor message has no CAN
ACCEL_WINDOW_US = 500_000


@dataclass
class EgoState:
    sample_token: str
    has_can: bool
    speed_mps: float | None = None
    long_accel_min: float | None = None
    yaw_rate: float | None = None
    brake_pressed: bool | None = None
    left_signal: bool | None = None
    right_signal: bool | None = None


def _load(can_root: Path, scene_name: str, message: str) -> list[dict]:
    path = can_root / f"{scene_name}_{message}.json"
    if not path.exists():
        return []
    return sorted(json.loads(path.read_text()), key=lambda m: m["utime"])


def _nearest(times: list[int], t: int) -> int:
    i = bisect.bisect_left(times, t)
    if i == 0:
        return 0
    if i == len(times):
        return len(times) - 1
    return i if times[i] - t < t - times[i - 1] else i - 1


def compute_ego_states(
    can_root: Path, scene_name: str, samples: list[tuple[str, int]]
) -> list[EgoState]:
    monitor = _load(can_root, scene_name, "vehicle_monitor")
    veh_info = _load(can_root, scene_name, "zoe_veh_info")
    m_times = [m["utime"] for m in monitor]
    v_times = [m["utime"] for m in veh_info]

    states = []
    for token, ts in samples:
        if not monitor:
            states.append(EgoState(token, False))
            continue
        msg = monitor[_nearest(m_times, ts)]
        if abs(msg["utime"] - ts) > MAX_GAP_US:
            states.append(EgoState(token, False))
            continue
        lo = bisect.bisect_left(v_times, ts - ACCEL_WINDOW_US)
        hi = bisect.bisect_right(v_times, ts + ACCEL_WINDOW_US)
        accels = [veh_info[i]["longitudinal_accel"] for i in range(lo, hi)]
        states.append(
            EgoState(
                sample_token=token,
                has_can=True,
                speed_mps=msg["vehicle_speed"] / 3.6,
                long_accel_min=min(accels) if accels else None,
                yaw_rate=math.radians(msg["yaw_rate"]),
                brake_pressed=msg["brake"] > 0,
                left_signal=bool(msg["left_signal"]),
                right_signal=bool(msg["right_signal"]),
            )
        )
    return states
