"""Data drops: named batches of nuScenes scenes, defined in drops.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from scenario_miner.nuscenes import NuScenesTables


@dataclass(frozen=True)
class Drop:
    name: str
    scenes: tuple[str, ...]


def load_drops(path: Path) -> list[Drop]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    return [Drop(d["name"], tuple(d["scenes"])) for d in data.get("drop", [])]


def get_drop(drops: list[Drop], name: str) -> Drop:
    for drop in drops:
        if drop.name == name:
            return drop
    known = ", ".join(d.name for d in drops)
    raise ValueError(f"unknown drop: {name}; known: {known}")


def check_drop_scenes(drop: Drop, tables: NuScenesTables) -> None:
    present = {s.name for s in tables.scenes}
    missing = [s for s in drop.scenes if s not in present]
    if missing:
        raise ValueError(
            f"drop {drop.name} has scenes missing from the dataset: {', '.join(missing)}"
        )
