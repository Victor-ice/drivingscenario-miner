from pathlib import Path

import pytest

from scenario_miner.drops import Drop, check_drop_scenes, get_drop, load_drops
from scenario_miner.nuscenes import load_tables

REPO_DROPS = Path(__file__).resolve().parent.parent / "drops.toml"


def test_load_drops_reads_repo_file():
    drops = load_drops(REPO_DROPS)
    assert [d.name for d in drops] == ["drop1", "drop2"]
    assert all(len(d.scenes) == 5 for d in drops)
    assert not set(drops[0].scenes) & set(drops[1].scenes)
    assert all(list(d.scenes) == sorted(d.scenes) for d in drops)
    assert drops[0].scenes[0] == "scene-0061" and drops[1].scenes[-1] == "scene-1100"


def test_get_drop_unknown_name_lists_known():
    drops = load_drops(REPO_DROPS)
    assert get_drop(drops, "drop2").name == "drop2"
    with pytest.raises(ValueError, match="unknown drop: drop9; known: drop1, drop2"):
        get_drop(drops, "drop9")


def test_check_drop_scenes_names_missing_scene(dataset_root):
    tables = load_tables(dataset_root, "v1.0-mini")
    check_drop_scenes(Drop("ok", ("scene-0001", "scene-0002")), tables)
    with pytest.raises(ValueError, match="scene-9999"):
        check_drop_scenes(Drop("bad", ("scene-0001", "scene-9999")), tables)
