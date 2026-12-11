"""One short function per tag. Each returns the numbers that fired it, or None.

Rules work in the ego frame (x forward, y left, metres). CAN rules return None when the sample
has no CAN data; map rules return None when the scene's city has no map.
"""

import math
import re
from collections.abc import Callable

from shapely.geometry import Point

from scenario_miner.tags import thresholds as T
from scenario_miner.tags.context import Box, SampleContext

Rule = Callable[[SampleContext], dict | None]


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
        if b.group == "pedestrian" and 0 < b.x <= T.PED_PATH_X_MAX and abs(b.y) <= T.PED_PATH_Y_MAX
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
    if re.search(r"\brain", ctx.scene_description, re.IGNORECASE):
        return {"description": ctx.scene_description}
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
}
