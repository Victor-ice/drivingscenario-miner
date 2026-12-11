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
    assert RULES["rain"](ctx(scene_description="Night, after rain")) is not None
    assert RULES["rain"](ctx()) is None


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
