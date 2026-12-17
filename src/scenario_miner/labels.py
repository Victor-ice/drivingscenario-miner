"""Next-move labels from the CAN bus (`next-move-v1`).

For a frame at time t the label says what the car does over the next 1.5 s, read off the
vehicle_monitor messages in [t, t + 1.5 s]. Rules, first match wins:
  1. stop       - speed of the message nearest t + 1.5 s is below STOPPED_SPEED
  2. turn_left / turn_right - |mean yaw rate| >= TURN_YAW_RATE and mean speed >= TURN_MIN_SPEED
  3. slow_down  - speed at t minus speed at t + 1.5 s is at least SLOW_DOWN_DROP_MPS
  4. keep_going
A frame is left unlabelled (never labelled from partial data) when there is no message within
MAX_GAP_US of t or of t + 1.5 s, or two consecutive messages in the window are more than
MAX_MESSAGE_GAP_US apart.
The thresholds are pre-registered and shared with the rule tags.
"""

import bisect
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine, bindparam, select, update
from sqlalchemy.orm import Session

from scenario_miner.db import TrainingFrame
from scenario_miner.tags.thresholds import STOPPED_SPEED, TURN_MIN_SPEED, TURN_YAW_RATE

LABEL_VERSION = "next-move-v1"
CLASSES = ("keep_going", "slow_down", "stop", "turn_left", "turn_right")
WINDOW_S = 1.5
SLOW_DOWN_DROP_MPS = 1.0
# Nearest-message check at t and t + 1.5 s: vehicle_monitor is a 2 Hz stream, so the nearest
# message is never further than half a period unless data is missing.
MAX_GAP_US = 500_000
# Hole check between consecutive messages inside the window. 1.5x the 0.5 s period: a gap means
# a MISSING message, not timestamp jitter. Measured on mini: ~17.9k of ~38k gaps were
# 500,000-510,000 us (jitter), only ~250 were real holes (> 0.9 s). A strict 500,000 dropped
# about 85% of frames. Decided at the data check, before any training.
MAX_MESSAGE_GAP_US = 750_000
# Training classes: left and right turns are merged. turn_right has 92/92 frames in scene-0916
# only, so under scene-level folds it can never be both trained and tested. Merge rule: fewer
# than 30 frames OR fewer than 2 scenes. Decided from label counts before any training (spec
# commit 1af78b8). Stored labels keep left/right; the merge is applied when the pool is loaded.
MERGED_CLASSES: dict[str, str] = {"turn_left": "turn", "turn_right": "turn"}

_WINDOW_US = int(WINDOW_S * 1_000_000)


def training_class(label: str) -> str:
    """The class a stored label trains and is scored as (MERGED_CLASSES applied)."""
    return MERGED_CLASSES.get(label, label)


@dataclass
class CanSeries:
    """vehicle_monitor of one scene: times in microseconds, speed in m/s, yaw rate in rad/s."""

    times: list[int]
    speed: list[float]
    yaw: list[float]

    @classmethod
    def load(cls, can_root: Path, scene_name: str) -> "CanSeries | None":
        path = Path(can_root) / f"{scene_name}_vehicle_monitor.json"
        if not path.exists():
            return None
        messages = sorted(json.loads(path.read_text()), key=lambda m: m["utime"])
        if not messages:
            return None
        return cls(
            times=[m["utime"] for m in messages],
            speed=[m["vehicle_speed"] / 3.6 for m in messages],  # km/h -> m/s
            yaw=[math.radians(m["yaw_rate"]) for m in messages],  # deg/s -> rad/s
        )

    def nearest(self, t_us: int) -> int | None:
        """Index of the message nearest t_us, or None when it is further than MAX_GAP_US."""
        i = bisect.bisect_left(self.times, t_us)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(self.times)]
        best = min(candidates, key=lambda j: (abs(self.times[j] - t_us), j))
        return best if abs(self.times[best] - t_us) <= MAX_GAP_US else None


def current_state(series: CanSeries, t_us: int) -> tuple[float, float] | None:
    """(speed m/s, yaw rate rad/s) of the message nearest t_us, None when there is none near."""
    i = series.nearest(t_us)
    return None if i is None else (series.speed[i], series.yaw[i])


def next_move(series: CanSeries, t_us: int) -> str | None:
    """The class of the next 1.5 s from t_us, or None when the CAN data cannot support a label."""
    start = series.nearest(t_us)
    end = series.nearest(t_us + _WINDOW_US)
    if start is None or end is None:
        return None
    lo = bisect.bisect_left(series.times, t_us)
    hi = bisect.bisect_right(series.times, t_us + _WINDOW_US)
    if hi - lo < 1:
        return None
    times = series.times[lo:hi]
    if any(b - a > MAX_MESSAGE_GAP_US for a, b in zip(times, times[1:], strict=False)):
        return None
    if series.speed[end] < STOPPED_SPEED:
        return "stop"
    mean_yaw = sum(series.yaw[lo:hi]) / (hi - lo)
    mean_speed = sum(series.speed[lo:hi]) / (hi - lo)
    if abs(mean_yaw) >= TURN_YAW_RATE and mean_speed >= TURN_MIN_SPEED:
        return "turn_left" if mean_yaw > 0 else "turn_right"
    if series.speed[start] - series.speed[end] >= SLOW_DOWN_DROP_MPS:
        return "slow_down"
    return "keep_going"


@dataclass
class LabelSummary:
    per_scene: dict[str, Counter] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def totals(self) -> Counter:
        total: Counter = Counter()
        for counts in self.per_scene.values():
            total.update(counts)
        return total


def label_training_frames(engine: Engine, can_root: Path) -> LabelSummary:
    """Write label, label_version, speed_mps, yaw_rate; unsupported frames get all four NULL."""
    with Session(engine) as session:
        frames = session.execute(
            select(TrainingFrame.token, TrainingFrame.scene_name, TrainingFrame.timestamp).order_by(
                TrainingFrame.scene_name, TrainingFrame.timestamp, TrainingFrame.token
            )
        ).all()

    summary = LabelSummary()
    series_of: dict[str, CanSeries | None] = {}
    updates = []
    for token, scene, ts in frames:
        summary.per_scene.setdefault(scene, Counter())
        summary.dropped.setdefault(scene, 0)
        if scene not in series_of:
            series_of[scene] = CanSeries.load(can_root, scene)
        series = series_of[scene]
        label = next_move(series, ts) if series else None
        state = current_state(series, ts) if label else None
        if label is None or state is None:
            summary.dropped[scene] += 1
            updates.append(
                {"b_token": token, "label": None, "label_version": None, "speed": None, "yaw": None}
            )
            continue
        summary.per_scene[scene][label] += 1
        updates.append(
            {
                "b_token": token,
                "label": label,
                "label_version": LABEL_VERSION,
                "speed": state[0],
                "yaw": state[1],
            }
        )

    stmt = (
        update(TrainingFrame)
        .where(TrainingFrame.token == bindparam("b_token"))
        .values(
            label=bindparam("label"),
            label_version=bindparam("label_version"),
            speed_mps=bindparam("speed"),
            yaw_rate=bindparam("yaw"),
        )
    )
    with Session(engine) as session:
        for start in range(0, len(updates), 1000):
            session.connection().execute(stmt, updates[start : start + 1000])
        session.commit()
    return summary
