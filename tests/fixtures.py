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
