import math

import pytest

from scenario_miner.can_bus import EgoState
from scenario_miner.map_expansion import CityMap
from scenario_miner.tags.context import Box, SampleContext, is_motor_vehicle
from scenario_miner.tags.rules import RULES
from tests.fixtures import make_city_map

NO_CAN = EgoState("s", has_can=False)


def ego(**kw) -> EgoState:
    base = dict(
        sample_token="s", has_can=True, speed_mps=8.0, long_accel_min=0.0, yaw_rate=0.0,
        brake_pressed=False, left_signal=False, right_signal=False,
    )  # fmt: skip
    return EgoState(**{**base, **kw})


def ctx(**kw) -> SampleContext:
    base = dict(
        sample_token="s", scene_name="scene-0001", scene_description="Sunny", timestamp=0,
        ego_x=0.0, ego_y=0.0, ego_yaw=0.0, ego=ego(), boxes=[], city=None,
    )  # fmt: skip
    return SampleContext(**{**base, **kw})


def ped(x=0.0, y=0.0, gx=None, gy=None) -> Box:
    return Box("p", "human.pedestrian.adult", "pedestrian", ["pedestrian.moving"],
               x if gx is None else gx, y if gy is None else gy, x, y)  # fmt: skip


def bike(attrs) -> Box:
    return Box("b", "vehicle.bicycle", "vehicle", attrs, 5, 0, 5, 0)


@pytest.fixture
def city(tmp_path):
    return CityMap.from_file(make_city_map(tmp_path / "city.json"))


def test_pedestrian_in_path():
    assert RULES["pedestrian_in_path"](ctx(boxes=[ped(x=10, y=1)])) is not None


def test_pedestrian_beside_path():
    assert RULES["pedestrian_in_path"](ctx(boxes=[ped(x=10, y=4)])) is None


def test_pedestrian_behind():
    assert RULES["pedestrian_in_path"](ctx(boxes=[ped(x=-5, y=0)])) is None


def test_pedestrian_beside_the_car_is_not_in_path():
    # the ego origin is the rear axle; x = 0.38 is beside the car, not ahead of its bumper
    assert RULES["pedestrian_in_path"](ctx(boxes=[ped(x=0.38, y=2.39)])) is None
    assert RULES["pedestrian_in_path"](ctx(boxes=[ped(x=3.5, y=0.0)])) is not None


def test_motorcycle_rider_is_not_a_cyclist():
    moto = Box("m", "vehicle.motorcycle", "vehicle", ["cycle.with_rider"], 5, 0, 5, 0)
    assert RULES["cyclist"](ctx(boxes=[moto])) is None


def test_detail_reports_nearest_box():
    far, near = ped(x=15, y=0), ped(x=5, y=0)
    far.instance_token, near.instance_token = "a-far", "z-near"
    assert RULES["pedestrian_in_path"](ctx(boxes=[far, near]))["instance"] == "z-near"
    b1, b2 = bike(["cycle.with_rider"]), bike(["cycle.with_rider"])
    b1.instance_token, b1.x, b2.instance_token, b2.x = "a-far", 20, "z-near", 4
    assert RULES["cyclist"](ctx(boxes=[b1, b2]))["instance"] == "z-near"


def test_cyclist_needs_rider():
    assert RULES["cyclist"](ctx(boxes=[bike(["cycle.without_rider"])])) is None
    assert RULES["cyclist"](ctx(boxes=[bike(["cycle.with_rider"])])) is not None


def test_hard_braking():
    assert RULES["hard_braking"](ctx(ego=ego(long_accel_min=-3.5, brake_pressed=True)))


def test_braking_not_hard():
    assert RULES["hard_braking"](ctx(ego=ego(long_accel_min=-2.0, brake_pressed=True))) is None


def test_hard_decel_without_brake_pedal():
    assert RULES["hard_braking"](ctx(ego=ego(long_accel_min=-3.5, brake_pressed=False))) is None


def test_turn_sides():
    assert RULES["turning_left"](ctx(ego=ego(yaw_rate=0.2)))
    assert RULES["turning_right"](ctx(ego=ego(yaw_rate=-0.2)))
    assert RULES["turning_left"](ctx(ego=ego(yaw_rate=-0.2))) is None


def test_no_turn_when_nearly_stationary():
    assert RULES["turning_left"](ctx(ego=ego(yaw_rate=0.2, speed_mps=0.4))) is None


def test_stopped():
    assert RULES["stopped"](ctx(ego=ego(speed_mps=0.2)))
    assert RULES["stopped"](ctx(ego=ego(speed_mps=3.0))) is None


def test_no_can_no_can_tags():
    for t in ("stopped", "hard_braking", "turning_left"):
        assert RULES[t](ctx(ego=NO_CAN)) is None


def test_no_map_no_map_tags():
    assert RULES["at_intersection"](ctx(city=None)) is None
    assert RULES["pedestrian_on_crosswalk"](ctx(city=None, boxes=[ped(gx=14, gy=0)])) is None


def test_rain_from_description():
    assert RULES["rain"](ctx(scene_description="Rain, wet road")) is not None
    assert RULES["rain"](ctx()) is None


def test_after_rain_is_not_rain():
    # judged 0/10: scene-1094 "Night, after rain" shows a wet road, not falling rain
    assert RULES["rain"](ctx(scene_description="Night, after rain, many peds")) is None
    assert RULES["rain"](ctx(scene_description="After rain, then rain again")) is not None


def test_rain_needs_a_whole_word():
    for text in ("Train station", "Rough terrain", "Sunny"):
        assert RULES["rain"](ctx(scene_description=text)) is None
    assert RULES["rain"](ctx(scene_description="Rainy, wet roads")) is not None


def test_crosswalk_uses_map(city):
    assert RULES["pedestrian_on_crosswalk"](ctx(city=city, boxes=[ped(gx=14, gy=0)])) is not None
    assert RULES["pedestrian_on_crosswalk"](ctx(city=city, boxes=[ped(gx=30, gy=0)])) is None


def test_crosswalk_ignores_pedestrians_over_30m_away(city):
    far = ped(x=31, y=0, gx=14, gy=0)  # inside the crossing (x 12..16) but 31 m from the ego
    assert RULES["pedestrian_on_crosswalk"](ctx(city=city, ego_x=-17.0, boxes=[far])) is None
    near = ped(x=29, y=0, gx=14, gy=0)
    assert RULES["pedestrian_on_crosswalk"](ctx(city=city, ego_x=-15.0, boxes=[near])) is not None


def test_intersection_needs_connector_and_no_lane(city):
    # in the intersection segment, on a connector, on no lane -> tag
    assert RULES["at_intersection"](ctx(city=city, ego_x=0.0, ego_y=0.0)) is not None
    # in the intersection segment but not on a connector -> no tag
    assert RULES["at_intersection"](ctx(city=city, ego_x=8.0, ego_y=8.0)) is None
    # outside any intersection segment -> no tag
    assert RULES["at_intersection"](ctx(city=city, ego_x=40.0, ego_y=1.0)) is None


def test_intersection_on_a_lane_is_not_tagged(tmp_path):
    busy = CityMap.from_file(make_city_map(tmp_path / "busy.json", lane_on_connector=True))
    assert busy.lane_at(0, 0) is not None and busy.on_lane_connector(0, 0)
    assert RULES["at_intersection"](ctx(city=busy, ego_x=0.0, ego_y=0.0)) is None


def test_is_motor_vehicle():
    def v(cat, attrs=()):
        return Box("i", cat, "vehicle", list(attrs), 0, 0, 0, 0)

    assert is_motor_vehicle(v("vehicle.car", ["vehicle.moving"]))
    assert is_motor_vehicle(v("vehicle.bus.rigid"))
    assert not is_motor_vehicle(v("vehicle.car", ["vehicle.parked"]))
    assert not is_motor_vehicle(v("vehicle.motorcycle", ["cycle.without_rider"]))
    assert is_motor_vehicle(v("vehicle.motorcycle", ["cycle.with_rider"]))
    assert not is_motor_vehicle(v("vehicle.bicycle", ["cycle.with_rider"]))


# ---- sequence, lane and image rules -------------------------------------------------------

LANE_XY = {"lane-a": (30.0, 1.75), "lane-b": (30.0, 5.25), "lane-c": (80.0, 1.75)}


def car(x=10.0, y=0.0, parked=False, token="c", moving=True, yaw=0.0) -> Box:
    attrs = ["vehicle.parked"] if parked else (["vehicle.moving"] if moving else [])
    return Box(token, "vehicle.car", "vehicle", attrs, x, y, x, y, yaw)


def ctx_lanes(city, *lanes: str, signal=False) -> SampleContext:
    """Samples 0.5 s apart with the ego in the given lanes; returns the last one."""
    past: list[SampleContext] = []
    out = None
    for i, lane in enumerate(lanes):
        gx, gy = LANE_XY[lane]
        out = ctx(
            timestamp=i * 500_000, ego_x=gx, ego_y=gy, city=city, past=list(past),
            ego=ego(left_signal=signal, right_signal=False),
        )  # fmt: skip
        past.append(out)
    return out


def ctx_with_track(ys, parked=False, ego_lanes=None, city=None, yaw=0.0) -> SampleContext:
    """A car 15 m ahead of the final ego pose whose lateral offset goes through `ys`."""
    n = len(ys)
    lanes = ego_lanes or [None] * n
    final = LANE_XY[lanes[-1]] if lanes[-1] else (0.0, 0.0)
    past: list[SampleContext] = []
    out = None
    for i, (y, lane) in enumerate(zip(ys, lanes, strict=True)):
        ex, ey = LANE_XY[lane] if lane else final
        gx, gy = final[0] + 15.0, final[1] + y
        box = car(x=gx - ex, y=gy - ey, parked=parked, token="t", yaw=yaw)
        box.gx, box.gy = gx, gy
        out = ctx(
            timestamp=i * 500_000, ego_x=ex, ego_y=ey, city=city, boxes=[box], past=list(past)
        )
        past.append(out)
    return out


def ctx_at_stop_line(city, cars_between: int) -> SampleContext:
    # ego at (10, 1.75) facing +x, stopped; the stop line centre is at x = 18.5
    boxes = [car(x=5.0 + i, y=0.0, token=f"c{i}") for i in range(cars_between)]
    return ctx(ego_x=10.0, ego_y=1.75, ego=ego(speed_mps=0.0), city=city, boxes=boxes)


def test_cut_in():
    d = RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6]))
    assert d is not None and d["lateral_from"] == 3.0 and d["lateral_to"] == 0.6


def test_crossing_traffic_is_not_cut_in():
    # judged 2/18: 16 wrong hits were crossing or oncoming cars (heading 42-156 deg off ours);
    # the two real cut-ins were at 18 and 27 deg
    assert RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6], yaw=math.radians(27))) is not None
    assert RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6], yaw=math.radians(-27))) is not None
    assert RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6], yaw=math.radians(42))) is None
    assert RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6], yaw=math.radians(-150))) is None
    assert RULES["cut_in"](ctx_with_track([3.0, 2.4, 0.6], yaw=None)) is None


def test_no_cut_in_when_vehicle_stays_beside():
    assert RULES["cut_in"](ctx_with_track([3.0, 3.0, 2.9])) is None


def test_parked_car_never_cuts_in():
    assert RULES["cut_in"](ctx_with_track([3.0, 0.5], parked=True)) is None


def test_own_lane_change_is_not_cut_in(city):
    c = ctx_with_track([3.0, 0.6], ego_lanes=["lane-a", "lane-b"], city=city)
    assert RULES["ego_lane_change"](c) is not None
    assert RULES["cut_in"](c) is None


def test_cut_in_uses_the_current_ego_frame():
    # the car is always at the same global spot; the ego drifts toward it, so in the CURRENT
    # frame its offset never changes: no cut-in, even though in each old frame it differed
    past = ctx(timestamp=0, ego_x=0.0, ego_y=-3.0, boxes=[car(x=15, y=3.0, token="t")])
    past.boxes[0].gx, past.boxes[0].gy = 15.0, 0.0
    cur_box = car(x=15, y=0.0, token="t")
    cur_box.gx, cur_box.gy = 15.0, 0.0
    cur = ctx(timestamp=500_000, boxes=[cur_box], past=[past])
    assert RULES["cut_in"](cur) is None


def test_cut_in_detail_is_nearest_vehicle():
    a, b = ctx_with_track([3.0, 0.6]), ctx_with_track([3.0, 0.6])
    near = car(x=5, y=0.5, token="near")
    near.gx, near.gy = 5.0, 0.5
    far = a.boxes[0]
    p_near = car(x=5, y=3.0, token="near")
    p_near.gx, p_near.gy = 5.0, 3.0
    a.past[0].boxes.append(p_near)
    a.boxes.append(near)
    assert RULES["cut_in"](a)["instance"] == "near" and far.instance_token == "t"
    assert b.past


def test_ego_lane_change(city):
    d = RULES["ego_lane_change"](ctx_lanes(city, "lane-a", "lane-b"))
    assert d["signal_on"] is False
    assert isinstance(
        RULES["ego_lane_change"](ctx_lanes(city, "lane-a", "lane-b", signal=True))["signal_on"],
        bool,
    )


def test_lane_change_signal_matches_direction(city):
    # lane-a -> lane-b is to the left (+y) for an ego facing +x
    assert RULES["ego_lane_change"](ctx_lanes(city, "lane-a", "lane-b", signal=True))["signal_on"]


def test_successor_is_not_lane_change(city):
    assert RULES["ego_lane_change"](ctx_lanes(city, "lane-a", "lane-c")) is None


def test_no_lane_change_without_map_or_history():
    assert RULES["ego_lane_change"](ctx()) is None


def test_first_in_line(city):
    assert RULES["first_in_line"](ctx_at_stop_line(city, cars_between=0))


def test_not_first_in_line(city):
    assert RULES["first_in_line"](ctx_at_stop_line(city, cars_between=1)) is None


def test_parked_car_does_not_block_first_in_line(city):
    c = ctx_at_stop_line(city, cars_between=0)
    c.boxes = [car(x=5, y=0, parked=True)]
    assert RULES["first_in_line"](c)


def test_first_in_line_needs_stopped_can_and_map(city):
    c = ctx_at_stop_line(city, 0)
    c.ego = ego(speed_mps=3.0)
    assert RULES["first_in_line"](c) is None
    c.ego = NO_CAN
    assert RULES["first_in_line"](c) is None
    assert RULES["first_in_line"](ctx(ego=ego(speed_mps=0.0))) is None


def test_parked_rows_not_congestion():
    boxes = [car(x=10, y=4, parked=True, token=f"p{i}") for i in range(4)]
    assert RULES["congestion"](ctx(ego=ego(speed_mps=1.0), boxes=boxes)) is None


def test_congestion():
    boxes = [car(x=8 + 6 * i, y=0, token=f"c{i}") for i in range(3)]
    d = RULES["congestion"](ctx(ego=ego(speed_mps=1.0), boxes=boxes))
    assert d["vehicles"] == 3 and d["instance"] == "c0"


def test_oncoming_or_beside_vehicles_are_not_congestion():
    # judged 0/3: all three hits counted oncoming cars (about -155 deg) at a junction
    oncoming = [car(x=8 + 6 * i, y=0, token=f"c{i}", yaw=math.radians(-155)) for i in range(3)]
    assert RULES["congestion"](ctx(ego=ego(speed_mps=1.0), boxes=oncoming)) is None
    beside = [car(x=1.0 + i, y=-3, token=f"c{i}") for i in range(3)]  # behind our front bumper
    assert RULES["congestion"](ctx(ego=ego(speed_mps=1.0), boxes=beside)) is None
    unknown = [car(x=8 + 6 * i, y=0, token=f"c{i}", yaw=None) for i in range(3)]
    assert RULES["congestion"](ctx(ego=ego(speed_mps=1.0), boxes=unknown)) is None


def test_no_congestion_when_moving_or_without_can():
    boxes = [car(x=8 + 6 * i, y=0, token=f"c{i}") for i in range(3)]
    assert RULES["congestion"](ctx(ego=ego(speed_mps=6.0), boxes=boxes)) is None
    assert RULES["congestion"](ctx(ego=NO_CAN, boxes=boxes)) is None


def test_no_congestion_at_a_stop_line(city):
    boxes = [car(x=8 + 6 * i, y=0, token=f"c{i}") for i in range(3)]
    c = ctx(ego_x=10.0, ego_y=1.75, ego=ego(speed_mps=1.0), boxes=boxes, city=city)
    assert RULES["congestion"](c) is None


def test_night(monkeypatch):
    from scenario_miner.tags import thresholds

    monkeypatch.setattr(thresholds, "NIGHT_BRIGHTNESS", 60.0)
    assert RULES["night"](ctx(front_brightness=30.0)) is not None
    assert RULES["night"](ctx(front_brightness=120.0)) is None
    assert RULES["night"](ctx(front_brightness=None)) is None
    monkeypatch.setattr(thresholds, "NIGHT_BRIGHTNESS", None)
    assert RULES["night"](ctx(front_brightness=30.0)) is None


def test_relative_yaw_wraps():
    from scenario_miner.tags.context import relative_yaw

    assert relative_yaw(None, 0.0) is None
    assert relative_yaw(math.radians(170), math.radians(-170)) == pytest.approx(math.radians(-20))
    assert relative_yaw(0.5, 0.5) == pytest.approx(0.0)
