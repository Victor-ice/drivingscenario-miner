"""Synthetic nuScenes-format dataset for tests (no devkit, no real data)."""

import json
from pathlib import Path

from PIL import Image

SCENE_NAMES = ("scene-0001", "scene-0002")
FRAME_CHANNELS = ("CAM_FRONT", "CAM_BACK")
LOCATIONS = ("singapore-onenorth", "boston-seaport")
NON_KEYFRAME_TOKEN = "sd-nonkey"
# sample token -> LIDAR_TOP ego pose translation (distinct per sample)
LIDAR_EGO = {
    "sample-1-1": [10.0, 20.0, 0.5],
    "sample-1-2": [11.0, 21.0, 0.6],
    "sample-2-1": [30.0, 40.0, 0.7],
    "sample-2-2": [31.0, 41.0, 0.8],
}

_SENSORS = {
    "CAM_FRONT": "camera",
    "CAM_BACK": "camera",
    "LIDAR_TOP": "lidar",
}
_ANNOTATIONS = (
    ("vehicle.car", 3),
    ("human.pedestrian.adult", 1),
    ("movable_object.trafficcone", 1),
)


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows, indent=1))


def make_dataset(root: Path) -> Path:
    table_dir = root / "v1.0-mini"
    table_dir.mkdir(parents=True, exist_ok=True)

    sensors = [
        {"token": f"sensor-{ch}", "channel": ch, "modality": mod} for ch, mod in _SENSORS.items()
    ]
    calibrated = [
        {
            "token": f"calib-{ch}",
            "sensor_token": f"sensor-{ch}",
            "translation": [1.0, 0.0, 1.5],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "camera_intrinsic": (
                [[1266.4, 0.0, 816.3], [0.0, 1266.4, 491.5], [0.0, 0.0, 1.0]]
                if mod == "camera"
                else []
            ),
        }
        for ch, mod in _SENSORS.items()
    ]
    categories = [
        {"token": f"cat-{i}", "name": name, "description": f"{name} description"}
        for i, (name, _) in enumerate(_ANNOTATIONS)
    ]
    instances = [
        {"token": f"inst-{i}", "category_token": f"cat-{i}", "nbr_annotations": n}
        for i, (_, n) in enumerate(_ANNOTATIONS)
    ]

    attribute_names = (
        "vehicle.moving",
        "vehicle.stopped",
        "vehicle.parked",
        "cycle.with_rider",
        "cycle.without_rider",
        "pedestrian.sitting_lying_down",
        "pedestrian.standing",
        "pedestrian.moving",
    )
    attrs = [
        {"token": f"attr-{n}", "name": n, "description": f"{n} description"}
        for n in attribute_names
    ]
    visibility = [
        {"token": str(i), "level": lvl, "description": f"visibility {lvl}"}
        for i, lvl in enumerate(("v0-40", "v40-60", "v60-80", "v80-100"), start=1)
    ]

    logs, scenes, samples, sample_data, ego_poses, annotations = [], [], [], [], [], []
    color_idx = 0
    ts = 1_532_402_927_000_000

    def add_sd(token, sample_token, channel, filename, is_key, pose_xyz):
        ego_poses.append(
            {
                "token": f"ego-{token}",
                "translation": pose_xyz,
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "timestamp": ts,
            }
        )
        is_cam = _SENSORS[channel] == "camera"
        sample_data.append(
            {
                "token": token,
                "sample_token": sample_token,
                "ego_pose_token": f"ego-{token}",
                "calibrated_sensor_token": f"calib-{channel}",
                "filename": filename,
                "fileformat": "jpg" if is_cam else "pcd",
                "width": 16 if is_cam else 0,
                "height": 16 if is_cam else 0,
                "timestamp": ts,
                "is_key_frame": is_key,
                "prev": "",
                "next": "",
            }
        )

    def write_image(filename: str) -> None:
        nonlocal color_idx
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        color = ((color_idx * 40) % 256, (color_idx * 90 + 30) % 256, (color_idx * 17 + 60) % 256)
        color_idx += 1
        Image.new("RGB", (16, 16), color).save(path, "JPEG")

    for si, (scene_name, location) in enumerate(zip(SCENE_NAMES, LOCATIONS, strict=True), start=1):
        logs.append(
            {
                "token": f"log-{si}",
                "location": location,
                "logfile": f"log-file-{si}",
                "vehicle": "n008",
                "date_captured": "2018-07-24-11-22-45",
            }
        )
        sample_tokens = [f"sample-{si}-{k}" for k in (1, 2)]
        scenes.append(
            {
                "token": f"scene-tok-{si}",
                "name": scene_name,
                "description": f"Synthetic {scene_name}",
                "log_token": f"log-{si}",
                "nbr_samples": 2,
                "first_sample_token": sample_tokens[0],
                "last_sample_token": sample_tokens[-1],
            }
        )
        for k, st in enumerate(sample_tokens):
            ts += 500_000
            samples.append(
                {
                    "token": st,
                    "timestamp": ts,
                    "scene_token": f"scene-tok-{si}",
                    "prev": sample_tokens[k - 1] if k else "",
                    "next": sample_tokens[k + 1] if k + 1 < len(sample_tokens) else "",
                }
            )
            for ch in _SENSORS:
                token = f"sd-{st}-{ch}"
                if ch == "LIDAR_TOP":
                    filename = f"samples/{ch}/{token}.pcd.bin"
                    pose = LIDAR_EGO[st]
                else:
                    filename = f"samples/{ch}/{token}.jpg"
                    write_image(filename)
                    pose = [LIDAR_EGO[st][0] + 0.1, LIDAR_EGO[st][1] + 0.1, LIDAR_EGO[st][2]]
                add_sd(token, st, ch, filename, True, pose)

    # one non-keyframe CAM_FRONT row (sweep) on the first sample
    sweep_file = f"sweeps/CAM_FRONT/{NON_KEYFRAME_TOKEN}.jpg"
    write_image(sweep_file)
    add_sd(NON_KEYFRAME_TOKEN, "sample-1-1", "CAM_FRONT", sweep_file, False, [9.0, 19.0, 0.4])

    n = 0
    for i, (name, count) in enumerate(_ANNOTATIONS):
        for _ in range(count):
            annotations.append(
                {
                    "token": f"ann-{n}",
                    "sample_token": "sample-1-1",
                    "instance_token": f"inst-{i}",
                    "visibility_token": "4",
                    "attribute_tokens": ["attr-vehicle.moving"] if name == "vehicle.car" else [],
                    "translation": [float(n), 0.0, 0.0],
                    "size": [1.8, 4.5, 1.6],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "num_lidar_pts": 10,
                    "num_radar_pts": 0,
                    "prev": "",
                    "next": "",
                }
            )
            n += 1

    for name, rows in {
        "log": logs,
        "scene": scenes,
        "sample": samples,
        "sample_data": sample_data,
        "ego_pose": ego_poses,
        "calibrated_sensor": calibrated,
        "sensor": sensors,
        "sample_annotation": annotations,
        "instance": instances,
        "category": categories,
        "attribute": attrs,
        "visibility": visibility,
    }.items():
        _write(table_dir / f"{name}.json", rows)
    return root


def make_city_map(path: Path, lane_on_connector: bool = False) -> Path:
    """Write a tiny map expansion JSON (intersection, lanes, crossing, stop line, car park)."""
    nodes: list[dict] = []
    polygons: list[dict] = []

    def poly(name: str, x0: float, x1: float, y0: float, y1: float) -> str:
        toks = []
        for i, (x, y) in enumerate([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]):
            nodes.append({"token": f"{name}-n{i}", "x": x, "y": y})
            toks.append(f"{name}-n{i}")
        polygons.append({"token": f"{name}-poly", "exterior_node_tokens": toks, "holes": []})
        return f"{name}-poly"

    def layer(name: str, *box: float, **extra) -> dict:
        return {"token": name, "polygon_token": poly(name, *box), **extra}

    lane_boxes = [
        ("lane-a", 20, 60, 0, 3.5),
        ("lane-b", 20, 60, 3.5, 7),
        ("lane-c", 60, 100, 0, 3.5),
    ]
    if lane_on_connector:  # a lane under the intersection's connector (not a real junction)
        lane_boxes.append(("lane-x", -1, 1, -1, 1))
    data = {
        "version": "1.3",
        "road_segment": [
            layer("road-x", -10, 10, -10, 10, is_intersection=True),
            layer("road-y", 20, 100, 0, 7, is_intersection=False),
        ],
        "lane": [layer(n, *b, lane_type="CAR") for n, *b in lane_boxes],
        "lane_connector": [layer("conn-1", -5, 5, -5, 5)],
        "ped_crossing": [layer("ped-1", 12, 16, -10, 10)],
        "stop_line": [layer("stop-1", 18, 19, 0, 3.5, stop_line_type="STOP_SIGN")],
        "carpark_area": [layer("park-1", -100, -80, -10, 10)],
        "node": nodes,
        "polygon": polygons,
        "connectivity": {
            "lane-a": {"incoming": [], "outgoing": ["lane-c"]},
            "lane-b": {"incoming": [], "outgoing": []},
            "lane-c": {"incoming": ["lane-a"], "outgoing": []},
        },
    }
    path.write_text(json.dumps(data))
    return path


def make_can_bus(
    root: Path,
    scene_name: str,
    t0: int,
    seconds: float,
    speed_mps: float,
    decel_at: float | None,
    yaw_rate_dps: float = 0.0,
    left_signal: int = 0,
    right_signal: int = 0,
) -> None:
    """Write synthetic vehicle_monitor (2 Hz, km/h, deg/s) and zoe_veh_info (100 Hz, m/s^2).

    After `decel_at` seconds the car brakes at -4 m/s^2 (brake pedal pressed).
    """
    can_dir = root / "can_bus"
    can_dir.mkdir(parents=True, exist_ok=True)

    def speed_at(t: float) -> float:
        if decel_at is None or t < decel_at:
            return speed_mps
        return max(0.0, speed_mps - 4.0 * (t - decel_at))

    def braking(t: float) -> bool:
        return decel_at is not None and t >= decel_at

    monitor = [
        {
            "utime": t0 + int(k * 500_000),
            "vehicle_speed": speed_at(k * 0.5) * 3.6,
            "yaw_rate": yaw_rate_dps,
            "brake": 3 if braking(k * 0.5) else 0,
            "brake_switch": 4 if braking(k * 0.5) else 1,
            "left_signal": left_signal,
            "right_signal": right_signal,
        }
        for k in range(int(seconds * 2) + 1)
    ]
    veh_info = [
        {"utime": t0 + k * 10_000, "longitudinal_accel": -4.0 if braking(k * 0.01) else 0.0}
        for k in range(int(seconds * 100) + 1)
    ]
    _write(can_dir / f"{scene_name}_vehicle_monitor.json", monitor)
    _write(can_dir / f"{scene_name}_zoe_veh_info.json", veh_info)


FIRST_SAMPLE_US = 1_532_402_927_000_000  # the dataset's clock starts here (samples every 0.5 s)


def add_maps_and_can(root: Path) -> Path:
    """Give both fixture scenes a map expansion file for their location and CAN bus files."""
    expansion = root / "maps" / "expansion"
    expansion.mkdir(parents=True, exist_ok=True)
    for location in LOCATIONS:
        make_city_map(expansion / f"{location}.json")
    make_can_bus(root, SCENE_NAMES[0], FIRST_SAMPLE_US, seconds=5.0, speed_mps=0.0, decel_at=None)
    make_can_bus(root, SCENE_NAMES[1], FIRST_SAMPLE_US, seconds=5.0, speed_mps=8.0, decel_at=1.2)
    return root


def add_front_sweeps(root: Path, per_scene: int = 8) -> list[str]:
    """Append `per_scene` CAM_FRONT sweeps (plus images) to each scene, return their tokens.

    Sweeps are spaced 0.15 s apart starting 0.2 s before the scene's first keyframe, so
    they fall before, between and after the keyframes. Each belongs to the latest sample
    at or before it (the first sample for the early ones), like real nuScenes sweeps.
    """
    table_dir = root / "v1.0-mini"
    samples = json.loads((table_dir / "sample.json").read_text())
    sample_data = json.loads((table_dir / "sample_data.json").read_text())
    ego_poses = json.loads((table_dir / "ego_pose.json").read_text())
    tokens: list[str] = []
    for si in (1, 2):
        scene = sorted(
            (s for s in samples if s["scene_token"] == f"scene-tok-{si}"),
            key=lambda s: s["timestamp"],
        )
        for k in range(per_scene):
            ts = scene[0]["timestamp"] - 200_000 + k * 150_000
            owner = [s for s in scene if s["timestamp"] <= ts]
            token = f"sd-sweep-{si}-{k}"
            filename = f"sweeps/CAM_FRONT/{token}.jpg"
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            n = si * 100 + k
            Image.new(
                "RGB", (16, 16), ((n * 31) % 256, (n * 57 + 11) % 256, (n * 13 + 90) % 256)
            ).save(path, "JPEG")
            ego_poses.append(
                {
                    "token": f"ego-{token}",
                    "translation": [0.0, 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "timestamp": ts,
                }
            )
            sample_data.append(
                {
                    "token": token,
                    "sample_token": (owner[-1] if owner else scene[0])["token"],
                    "ego_pose_token": f"ego-{token}",
                    "calibrated_sensor_token": "calib-CAM_FRONT",
                    "filename": filename,
                    "fileformat": "jpg",
                    "width": 16,
                    "height": 16,
                    "timestamp": ts,
                    "is_key_frame": False,
                    "prev": "",
                    "next": "",
                }
            )
            tokens.append(token)
    _write(table_dir / "sample_data.json", sample_data)
    _write(table_dir / "ego_pose.json", ego_poses)
    return tokens


def add_training_can(root: Path) -> Path:
    """CAN for the training-flow test: both scenes drive at 8 m/s and brake later on, so each
    scene has both keep_going and slow_down frames and every fold trains on two classes.
    Overwrites the files add_maps_and_can wrote (call it after that)."""
    make_can_bus(root, SCENE_NAMES[0], FIRST_SAMPLE_US, seconds=5.0, speed_mps=8.0, decel_at=2.0)
    make_can_bus(root, SCENE_NAMES[1], FIRST_SAMPLE_US, seconds=5.0, speed_mps=8.0, decel_at=1.6)
    return root
