"""Read nuScenes JSON tables directly, without the devkit."""

import json
from dataclasses import dataclass
from pathlib import Path

from scenario_miner.geometry import yaw_from_quaternion

CAMERA_CHANNELS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


@dataclass
class SceneRow:
    token: str
    name: str
    description: str
    location: str
    n_samples: int


@dataclass
class SampleRow:
    token: str
    scene_token: str
    timestamp: int
    ego_x: float
    ego_y: float
    ego_z: float
    ego_yaw: float


@dataclass
class FrameRow:
    token: str
    sample_token: str
    channel: str
    filename: str
    timestamp: int
    width: int
    height: int


@dataclass
class AnnotationRow:
    token: str
    sample_token: str
    category: str
    category_group: str
    instance_token: str
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    attributes: list[str]
    visibility: str
    num_lidar_pts: int


@dataclass
class NuScenesTables:
    scenes: list[SceneRow]
    samples: list[SampleRow]
    frames: list[FrameRow]
    annotations: list[AnnotationRow]


def category_group(name: str) -> str:
    """Coarse group for a nuScenes category name, e.g. 'vehicle.car' -> 'vehicle'."""
    if name.startswith("human."):
        return "pedestrian"
    return name.split(".", 1)[0]


def _load(table_dir: Path, name: str) -> list[dict]:
    path = table_dir / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"nuScenes table not found: {path}")
    with path.open() as f:
        return json.load(f)


def _by_token(rows: list[dict]) -> dict[str, dict]:
    return {r["token"]: r for r in rows}


def load_tables(root: Path, version: str) -> NuScenesTables:
    root = Path(root)
    table_dir = root / version
    if not table_dir.is_dir():
        raise FileNotFoundError(f"nuScenes table directory not found: {table_dir}")

    logs = _by_token(_load(table_dir, "log"))
    sensors = _by_token(_load(table_dir, "sensor"))
    calibrated = _by_token(_load(table_dir, "calibrated_sensor"))
    ego_poses = _by_token(_load(table_dir, "ego_pose"))
    categories = _by_token(_load(table_dir, "category"))
    instances = _by_token(_load(table_dir, "instance"))
    attributes = _by_token(_load(table_dir, "attribute"))
    visibilities = _by_token(_load(table_dir, "visibility"))

    scenes = [
        SceneRow(
            token=s["token"],
            name=s["name"],
            description=s["description"],
            location=logs[s["log_token"]]["location"],
            n_samples=s["nbr_samples"],
        )
        for s in _load(table_dir, "scene")
    ]

    sample_rows = _load(table_dir, "sample")
    lidar_ego: dict[str, tuple[list[float], list[float]]] = {}
    frames: list[FrameRow] = []
    for sd in _load(table_dir, "sample_data"):
        if not sd["is_key_frame"]:
            continue
        channel = sensors[calibrated[sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if channel == "LIDAR_TOP":
            pose = ego_poses[sd["ego_pose_token"]]
            lidar_ego[sd["sample_token"]] = (pose["translation"], pose["rotation"])
        elif channel in CAMERA_CHANNELS:
            frames.append(
                FrameRow(
                    token=sd["token"],
                    sample_token=sd["sample_token"],
                    channel=channel,
                    filename=sd["filename"],
                    timestamp=sd["timestamp"],
                    width=sd["width"],
                    height=sd["height"],
                )
            )

    samples = []
    for s in sample_rows:
        if s["token"] not in lidar_ego:
            raise ValueError(f"sample {s['token']} has no LIDAR_TOP keyframe")
        (x, y, z), rotation = lidar_ego[s["token"]]
        samples.append(
            SampleRow(
                token=s["token"],
                scene_token=s["scene_token"],
                timestamp=s["timestamp"],
                ego_x=x,
                ego_y=y,
                ego_z=z,
                ego_yaw=yaw_from_quaternion(rotation),
            )
        )

    annotations = []
    for a in _load(table_dir, "sample_annotation"):
        cat = categories[instances[a["instance_token"]]["category_token"]]["name"]
        annotations.append(
            AnnotationRow(
                token=a["token"],
                sample_token=a["sample_token"],
                category=cat,
                category_group=category_group(cat),
                instance_token=a["instance_token"],
                x=a["translation"][0],
                y=a["translation"][1],
                z=a["translation"][2],
                width=a["size"][0],
                length=a["size"][1],
                height=a["size"][2],
                yaw=yaw_from_quaternion(a["rotation"]),
                attributes=[attributes[t]["name"] for t in a["attribute_tokens"]],
                visibility=visibilities[a["visibility_token"]]["level"],
                num_lidar_pts=a["num_lidar_pts"],
            )
        )

    return NuScenesTables(scenes=scenes, samples=samples, frames=frames, annotations=annotations)
