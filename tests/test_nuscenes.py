import pytest

from scenario_miner.nuscenes import CAMERA_CHANNELS, category_group, load_tables
from tests.fixtures import LIDAR_EGO, NON_KEYFRAME_TOKEN


def test_load_counts(dataset_root):
    t = load_tables(dataset_root, "v1.0-mini")
    assert len(t.scenes) == 2
    assert len(t.samples) == 4
    assert len(t.frames) == 8
    assert len(t.annotations) == 5


def test_frames_are_camera_keyframes_only(dataset_root):
    t = load_tables(dataset_root, "v1.0-mini")
    assert all(f.channel in CAMERA_CHANNELS for f in t.frames)
    assert NON_KEYFRAME_TOKEN not in {f.token for f in t.frames}


def test_scene_location_from_log(dataset_root):
    t = load_tables(dataset_root, "v1.0-mini")
    scene = next(s for s in t.scenes if s.name == "scene-0001")
    assert scene.location == "singapore-onenorth"
    assert scene.n_samples == 2


def test_sample_ego_from_lidar_keyframe(dataset_root):
    t = load_tables(dataset_root, "v1.0-mini")
    for s in t.samples:
        assert [s.ego_x, s.ego_y, s.ego_z] == LIDAR_EGO[s.token]


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        load_tables(tmp_path / "nope", "v1.0-mini")


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("vehicle.car", "vehicle"),
        ("vehicle.bicycle", "vehicle"),
        ("human.pedestrian.adult", "pedestrian"),
        ("movable_object.trafficcone", "movable_object"),
        ("human.other", "pedestrian"),
        ("animal", "animal"),
    ],
)
def test_category_group(name, group):
    assert category_group(name) == group


def test_annotation_geometry_and_attributes(dataset_root):
    t = load_tables(dataset_root, "v1.0-mini")
    a = next(a for a in t.annotations if a.category == "vehicle.car")
    assert a.instance_token and a.length > a.width > 0
    assert a.attributes == ["vehicle.moving"]
    assert a.visibility == "v80-100"
    assert all(isinstance(s.ego_yaw, float) for s in t.samples)
