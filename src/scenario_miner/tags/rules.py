"""One short function per tag. Each returns the numbers that fired it, or None.

Rules work in the ego frame (x forward, y left, metres). CAN rules return None when the sample
has no CAN data; map rules return None when the scene's city has no map.
"""

import math
import re
from collections.abc import Callable

import numpy as np
from shapely.geometry import Point

from scenario_miner.geometry import to_ego
from scenario_miner.tags import thresholds as T
from scenario_miner.tags.context import Box, SampleContext, is_motor_vehicle

Rule = Callable[[SampleContext], dict | None]


def _same_direction(box: Box) -> bool:
    """Heading known and within SAME_DIRECTION_DEG of the ego's (not crossing or oncoming)."""
    return box.yaw is not None and abs(math.degrees(box.yaw)) <= T.SAME_DIRECTION_DEG


def _nearest_detail(boxes: list[Box]) -> dict | None:
    if not boxes:
        return None
    b = min(boxes, key=lambda b: (math.hypot(b.x, b.y), b.instance_token))
    return {"instance": b.instance_token, "x": round(b.x, 2), "y": round(b.y, 2)}


def at_intersection(ctx: SampleContext) -> dict | None:
    city = ctx.city
    if city is None:
        return None
    x, y = ctx.ego_x, ctx.ego_y
    # Flag alone is not enough (every segment is flagged in two cities): require a lane connector
    # and no lane under the ego.
    if city.in_intersection(x, y) and city.on_lane_connector(x, y) and city.lane_at(x, y) is None:
        return {"x": float(x), "y": float(y)}
    return None


def pedestrian_in_path(ctx: SampleContext) -> dict | None:
    hits = [
        b
        for b in ctx.boxes
        if b.group == "pedestrian"
        and T.PED_PATH_X_MIN <= b.x <= T.PED_PATH_X_MAX
        and abs(b.y) <= T.PED_PATH_Y_MAX
    ]
    return _nearest_detail(hits)


def pedestrian_on_crosswalk(ctx: SampleContext) -> dict | None:
    if ctx.city is None:
        return None
    crossings = ctx.city.ped_crossings_near(ctx.ego_x, ctx.ego_y, T.NEAR_RADIUS)
    for b in ctx.boxes:
        if b.group != "pedestrian" or math.hypot(b.x, b.y) > T.NEAR_RADIUS:
            continue
        if any(c.intersects(Point(b.gx, b.gy)) for c in crossings):
            return {"instance": b.instance_token, "x": round(b.x, 2), "y": round(b.y, 2)}
    return None


def cyclist(ctx: SampleContext) -> dict | None:
    hits = [
        b
        for b in ctx.boxes
        if b.category == "vehicle.bicycle"
        and "cycle.with_rider" in b.attributes
        and math.hypot(b.x, b.y) <= T.NEAR_RADIUS
    ]
    return _nearest_detail(hits)


def stopped(ctx: SampleContext) -> dict | None:
    if not ctx.ego.has_can or ctx.ego.speed_mps is None:
        return None
    if ctx.ego.speed_mps < T.STOPPED_SPEED:
        return {"speed_mps": round(ctx.ego.speed_mps, 3)}
    return None


def _turn(ctx: SampleContext, sign: int) -> dict | None:
    e = ctx.ego
    if not e.has_can or e.yaw_rate is None or e.speed_mps is None:
        return None
    if sign * e.yaw_rate >= T.TURN_YAW_RATE and e.speed_mps >= T.TURN_MIN_SPEED:
        return {"yaw_rate": round(e.yaw_rate, 3), "speed_mps": round(e.speed_mps, 2)}
    return None


def turning_left(ctx: SampleContext) -> dict | None:
    return _turn(ctx, +1)


def turning_right(ctx: SampleContext) -> dict | None:
    return _turn(ctx, -1)


def hard_braking(ctx: SampleContext) -> dict | None:
    e = ctx.ego
    if not e.has_can or e.long_accel_min is None or not e.brake_pressed:
        return None
    if e.long_accel_min <= T.HARD_BRAKE_ACCEL:
        return {"long_accel_min": round(e.long_accel_min, 2)}
    return None


def rain(ctx: SampleContext) -> dict | None:
    text = ctx.scene_description
    for phrase in T.NOT_RAIN_PHRASES:
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text, flags=re.IGNORECASE)
    if re.search(r"\brain", text, re.IGNORECASE):
        return {"description": ctx.scene_description}
    return None


def _lane_change_between(prev: SampleContext, cur: SampleContext) -> dict | None:
    """The ego moved to a lane that is not a successor of the one it was in."""
    if cur.city is None:
        return None
    old = cur.city.lane_at(prev.ego_x, prev.ego_y)
    new = cur.city.lane_at(cur.ego_x, cur.ego_y)
    if old is None or new is None or old == new or cur.city.is_successor(old, new):
        return None
    signal = bool(prev.ego.left_signal or prev.ego.right_signal) or bool(
        cur.ego.left_signal or cur.ego.right_signal
    )
    if prev.has_heading:
        # which side did we move to, seen from the previous heading? then the matching signal
        here = np.array([[cur.ego_x, cur.ego_y]])
        side = to_ego(here, prev.ego_x, prev.ego_y, prev.ego_yaw)[0][1]
        left = side > 0
        signal = bool(
            (prev.ego.left_signal or cur.ego.left_signal)
            if left
            else (prev.ego.right_signal or cur.ego.right_signal)
        )
    return {"from_lane": old, "to_lane": new, "signal_on": signal}


def ego_lane_change(ctx: SampleContext) -> dict | None:
    if not ctx.past:
        return None
    return _lane_change_between(ctx.past[-1], ctx)


def cut_in(ctx: SampleContext) -> dict | None:
    chain = [*ctx.past, ctx]
    # our own lane change makes cars in the target lane look like cut-ins: skip the window
    if any(_lane_change_between(a, b) for a, b in zip(chain, chain[1:], strict=False)):
        return None
    recent = ctx.past[-6:]
    hits = []
    for b in ctx.boxes:
        if not is_motor_vehicle(b) or not (0 < b.x <= T.CUT_IN_X_MAX) or abs(b.y) > T.CUT_IN_Y_TO:
            continue
        if not _same_direction(b):  # crossing or oncoming traffic passes our lane, never joins it
            continue
        earlier = [
            abs(
                float(
                    to_ego(np.array([[pb.gx, pb.gy]]), ctx.ego_x, ctx.ego_y, ctx.ego_yaw)[0][1]
                )
            )
            for p in recent
            for pb in p.boxes
            if pb.instance_token == b.instance_token
        ]
        if earlier and max(earlier) > T.CUT_IN_Y_FROM:
            hits.append((b, max(earlier)))
    if not hits:
        return None
    b, lateral_from = min(hits, key=lambda h: (math.hypot(h[0].x, h[0].y), h[0].instance_token))
    return {
        "instance": b.instance_token,
        "x": round(b.x, 2),
        "y": round(b.y, 2),
        "lateral_from": round(lateral_from, 2),
        "lateral_to": round(abs(b.y), 2),
    }


def _stop_line_ahead(ctx: SampleContext) -> tuple[float, float] | None:
    """Ego-frame (x, y) of the nearest stop line ahead (within the first-in-line limits)."""
    if ctx.city is None or not ctx.has_heading:
        return None
    found = []
    for line in ctx.city.stop_lines_near(ctx.ego_x, ctx.ego_y, T.FIRST_IN_LINE_X_MAX + 10):
        c = line.centroid
        x, y = to_ego(np.array([[c.x, c.y]]), ctx.ego_x, ctx.ego_y, ctx.ego_yaw)[0]
        if 0 < x <= T.FIRST_IN_LINE_X_MAX and abs(y) <= T.FIRST_IN_LINE_Y_MAX:
            found.append((float(x), float(y)))
    return min(found) if found else None


def first_in_line(ctx: SampleContext) -> dict | None:
    if not ctx.ego.has_can or ctx.ego.speed_mps is None or ctx.city is None:
        return None
    if ctx.ego.speed_mps >= T.STOPPED_SPEED:
        return None
    line = _stop_line_ahead(ctx)
    if line is None:
        return None
    blockers = [
        b
        for b in ctx.boxes
        if is_motor_vehicle(b)
        and T.FIRST_IN_LINE_CORRIDOR_X_MIN <= b.x <= line[0]
        and abs(b.y) <= T.CORRIDOR_HALF_WIDTH
    ]
    if blockers:
        return None
    return {"stop_line_x": round(line[0], 2), "stop_line_y": round(line[1], 2)}


def congestion(ctx: SampleContext) -> dict | None:
    if not ctx.ego.has_can or ctx.ego.speed_mps is None or ctx.ego.speed_mps >= T.CONGESTION_SPEED:
        return None
    if _stop_line_ahead(ctx) is not None:
        return None
    ahead = [
        b
        for b in ctx.boxes
        if is_motor_vehicle(b)
        and T.CONGESTION_X_MIN <= b.x <= T.CONGESTION_X_MAX
        and abs(b.y) <= T.CONGESTION_Y_MAX
        and _same_direction(b)  # queueing traffic goes our way; oncoming cars are not a queue
    ]
    if len(ahead) < T.CONGESTION_MIN_VEHICLES:
        return None
    return {"vehicles": len(ahead), **(_nearest_detail(ahead) or {})}


def night(ctx: SampleContext) -> dict | None:
    if T.NIGHT_BRIGHTNESS is None or ctx.front_brightness is None:
        return None
    if ctx.front_brightness < T.NIGHT_BRIGHTNESS:
        return {"brightness": round(ctx.front_brightness, 1)}
    return None


RULES: dict[str, Rule] = {
    "at_intersection": at_intersection,
    "pedestrian_in_path": pedestrian_in_path,
    "pedestrian_on_crosswalk": pedestrian_on_crosswalk,
    "cyclist": cyclist,
    "stopped": stopped,
    "turning_left": turning_left,
    "turning_right": turning_right,
    "hard_braking": hard_braking,
    "rain": rain,
    "ego_lane_change": ego_lane_change,  # before cut_in, which skips lane-change windows
    "cut_in": cut_in,
    "first_in_line": first_in_line,
    "congestion": congestion,
    "night": night,
}
