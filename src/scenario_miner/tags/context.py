"""Per-sample context the tag rules read: ego state, boxes in the ego frame, map, history."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from scenario_miner.can_bus import EgoState, compute_ego_states
from scenario_miner.db import Annotation, Frame, Sample, Scene
from scenario_miner.geometry import to_ego
from scenario_miner.map_expansion import CityMap, load_city_map
from scenario_miner.tags.thresholds import HISTORY_SECONDS


@dataclass
class Box:
    instance_token: str
    category: str
    group: str
    attributes: list[str]
    gx: float  # global position
    gy: float
    x: float  # position in the sample's ego frame (x forward, y left)
    y: float
    # heading relative to the ego's (radians, -pi..pi, 0 = same direction); None if unknown
    yaw: float | None = None


def relative_yaw(box_yaw: float | None, ego_yaw: float) -> float | None:
    """Box heading minus ego heading, wrapped to -pi..pi."""
    if box_yaw is None:
        return None
    return math.atan2(math.sin(box_yaw - ego_yaw), math.cos(box_yaw - ego_yaw))


def is_motor_vehicle(box: Box) -> bool:
    """Cars, trucks, buses, trailers, construction and emergency vehicles, and motorcycles with
    a rider. Never a parked vehicle."""
    if "vehicle.parked" in box.attributes:
        return False
    name = box.category
    if name == "vehicle.motorcycle":
        return "cycle.with_rider" in box.attributes
    return (
        name in ("vehicle.car", "vehicle.truck", "vehicle.trailer", "vehicle.construction")
        or name.startswith("vehicle.bus.")
        or name.startswith("vehicle.emergency.")
    )


@dataclass
class SampleContext:
    sample_token: str
    scene_name: str
    scene_description: str
    timestamp: int
    ego_x: float
    ego_y: float
    ego_yaw: float
    ego: EgoState
    boxes: list[Box]
    city: CityMap | None
    past: list["SampleContext"] = field(default_factory=list)  # earlier samples, oldest first
    front_brightness: float | None = None
    has_heading: bool = True  # False when ego_yaw is unknown: boxes cannot be placed, so none


def _boxes(annotations: list[Annotation], ego_x: float, ego_y: float, ego_yaw: float) -> list[Box]:
    anns = [a for a in annotations if a.x is not None and a.y is not None]
    if not anns:
        return []  # to_ego needs an (N, 2) array with N > 0
    local = to_ego(np.array([[a.x, a.y] for a in anns]), ego_x, ego_y, ego_yaw)
    return [
        Box(
            instance_token=a.instance_token or a.token,
            category=a.category,
            group=a.category_group,
            attributes=list(a.attributes or []),
            gx=float(a.x),
            gy=float(a.y),
            x=float(lx),
            y=float(ly),
            yaw=relative_yaw(a.yaw, ego_yaw),
        )
        for a, (lx, ly) in zip(anns, local, strict=True)
    ]


def front_brightness(path: Path) -> float | None:
    """Mean grey level (0-255) of an image shrunk to at most 64x64; None if unreadable."""
    try:
        with Image.open(path) as img:
            grey = img.convert("L")
            grey.thumbnail((64, 64))
            return float(np.asarray(grey, dtype=float).mean())
    except OSError:
        return None


def build_contexts(
    engine: Engine, data_root: Path, scene_names: set[str] | None = None
) -> list[SampleContext]:
    """One context per sample, ordered by scene then time (only scene_names if given)."""
    contexts: list[SampleContext] = []
    with Session(engine) as session:
        query = select(Scene).order_by(Scene.name)
        if scene_names is not None:
            query = query.where(Scene.name.in_(scene_names))
        scenes = session.scalars(query).all()
        for scene in scenes:
            samples = session.scalars(
                select(Sample).where(Sample.scene_token == scene.token).order_by(Sample.timestamp)
            ).all()
            if not samples:
                continue
            states = compute_ego_states(
                data_root / "can_bus", scene.name, [(s.token, s.timestamp) for s in samples]
            )
            city = load_city_map(data_root / "maps", scene.location)
            anns: dict[str, list[Annotation]] = {s.token: [] for s in samples}
            for a in session.scalars(
                select(Annotation).where(Annotation.sample_token.in_(list(anns)))
            ):
                anns[a.sample_token].append(a)

            files = dict(
                session.execute(
                    select(Frame.sample_token, Frame.filename).where(
                        Frame.channel == "CAM_FRONT", Frame.sample_token.in_(list(anns))
                    )
                ).all()
            )

            scene_ctxs: list[SampleContext] = []
            for s, state in zip(samples, states, strict=True):
                sample_anns = sorted(anns[s.token], key=lambda a: a.token)
                has_heading = s.ego_yaw is not None
                yaw = s.ego_yaw if has_heading else 0.0
                ctx = SampleContext(
                    sample_token=s.token,
                    scene_name=scene.name,
                    scene_description=scene.description,
                    timestamp=s.timestamp,
                    ego_x=s.ego_x,
                    ego_y=s.ego_y,
                    ego_yaw=yaw,
                    ego=state,
                    boxes=_boxes(sample_anns, s.ego_x, s.ego_y, yaw) if has_heading else [],
                    city=city,
                    has_heading=has_heading,
                    front_brightness=(
                        front_brightness(data_root / files[s.token]) if s.token in files else None
                    ),
                )
                window_us = int(HISTORY_SECONDS * 1_000_000)
                ctx.past = [p for p in scene_ctxs if ctx.timestamp - p.timestamp <= window_us]
                scene_ctxs.append(ctx)
            contexts.extend(scene_ctxs)
    return contexts
