import pytest

from scenario_miner.map_expansion import CityMap, load_city_map
from tests.fixtures import make_city_map


@pytest.fixture
def city(tmp_path):
    return CityMap.from_file(make_city_map(tmp_path / "city.json"))


def test_intersection(city):
    assert city.in_intersection(0, 0) and not city.in_intersection(40, 1)


def test_lane_at(city):
    assert city.lane_at(40, 1) == "lane-a" and city.lane_at(40, 5) == "lane-b"
    assert city.lane_at(0, 0) is None


def test_successor(city):
    assert city.is_successor("lane-a", "lane-c") and not city.is_successor("lane-a", "lane-b")


def test_successor_via_connector(city):
    city.connectivity["lane-b"]["outgoing"] = ["conn-1"]
    city.connectivity["conn-1"] = {"incoming": ["lane-b"], "outgoing": ["lane-c"]}
    assert city.is_successor("lane-b", "lane-c")


def test_near_queries(city):
    assert len(city.ped_crossings_near(10, 0, 5)) == 1 and city.stop_lines_near(100, 0, 5) == []


def test_carpark(city):
    assert city.in_carpark(-90, 0)


def test_missing_location(tmp_path):
    assert load_city_map(tmp_path, "nowhere") is None


def test_load_city_map_is_cached(tmp_path):
    (tmp_path / "expansion").mkdir()
    make_city_map(tmp_path / "expansion" / "town.json")
    assert load_city_map(tmp_path, "town") is load_city_map(tmp_path, "town")


def test_on_lane_connector(city):
    assert city.on_lane_connector(0, 0) and not city.on_lane_connector(40, 1)
