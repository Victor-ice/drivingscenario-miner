import importlib.util
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from scenario_miner.db import EMBEDDING_DIM, Frame, Sample, Scene
from scenario_miner.near_duplicates import mark_near_duplicates

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "near_dup_sheets.py"


def load_script():
    spec = importlib.util.spec_from_file_location("near_dup_sheets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vec(angle_deg: float) -> list[float]:
    a = np.radians(angle_deg)
    v = np.zeros(EMBEDDING_DIM)
    v[0], v[1] = np.cos(a), np.sin(a)
    return v.tolist()


def seed(engine, scene: str, channel: str, vectors: list[list[float] | None]) -> list[str]:
    """One scene with one sample and one frame per vector (None = no embedding)."""
    tokens = []
    with Session(engine) as s, s.begin():
        if s.get(Scene, f"t-{scene}") is None:
            s.add(Scene(token=f"t-{scene}", name=scene, description="", location="x", n_samples=1))
        s.flush()
        for i, v in enumerate(vectors):
            s.add(
                Sample(
                    token=f"smp-{scene}-{channel}-{i}",
                    scene_token=f"t-{scene}",
                    timestamp=i,
                    ego_x=0,
                    ego_y=0,
                    ego_z=0,
                )
            )
            s.flush()
            tok = f"fr-{scene}-{channel}-{i}"
            s.add(
                Frame(
                    token=tok,
                    sample_token=f"smp-{scene}-{channel}-{i}",
                    channel=channel,
                    filename=f"{tok}.jpg",
                    timestamp=i,
                    width=1,
                    height=1,
                    embedding=v,
                )
            )
            tokens.append(tok)
    return tokens


def test_static_run_collapses_to_one_kept_frame(engine):
    toks = seed(engine, "scene-a", "CAM_FRONT", [vec(0)] * 5)
    assert mark_near_duplicates(engine, {"scene-a"}, 0.95) == set(toks[1:])


def test_slow_drift_is_not_chained(engine):
    # 15 degrees apart: cos 0.966 to the previous frame, but 30 degrees (0.866) to the kept one.
    toks = seed(engine, "scene-a", "CAM_FRONT", [vec(0), vec(15), vec(30), vec(45)])
    marked = mark_near_duplicates(engine, {"scene-a"}, 0.95)
    assert marked == {toks[1], toks[3]}  # toks[2] became the new kept frame


def test_cameras_and_scenes_are_independent(engine):
    a = seed(engine, "scene-a", "CAM_FRONT", [vec(0), vec(0)])
    back = seed(engine, "scene-a", "CAM_BACK", [vec(0), vec(0)])
    b = seed(engine, "scene-b", "CAM_FRONT", [vec(0), vec(0)])
    assert mark_near_duplicates(engine, {"scene-a", "scene-b"}, 0.95) == {a[1], back[1], b[1]}
    assert mark_near_duplicates(engine, {"scene-b"}, 0.95) == {b[1]}


def test_frames_without_embedding_are_skipped(engine):
    toks = seed(engine, "scene-a", "CAM_FRONT", [vec(0), None, vec(0)])
    assert mark_near_duplicates(engine, {"scene-a"}, 0.95) == {toks[2]}


def test_choose_cutoff_rule():
    ns = load_script()
    yes, no = True, False
    good = [yes] * 9 + [no]  # exactly 90 %
    # every band from 0.93 up is >= 90 % nothing-new, 0.90 is not
    assert (
        ns.choose_cutoff(
            {
                "0.90-0.93": [yes, no, no, no],
                "0.93-0.95": good,
                "0.95-0.97": good,
                "0.97-0.99": [yes] * 4,
                "0.99-1.00": [yes] * 4,
            }
        )
        == 0.93
    )
    # a bad middle band stops the walk down
    assert (
        ns.choose_cutoff(
            {
                "0.90-0.93": [yes] * 4,
                "0.93-0.95": [yes, no],
                "0.95-0.97": [yes] * 4,
                "0.97-0.99": [yes] * 4,
                "0.99-1.00": [yes] * 4,
            }
        )
        == 0.95
    )
    # even the top band fails
    assert ns.choose_cutoff({"0.99-1.00": [yes, no], "0.97-0.99": [yes] * 4}) is None
    assert ns.choose_cutoff({}) is None


def test_sheet_script_refuses_to_overwrite_judging(tmp_path, monkeypatch):
    ns = load_script()
    filled = tmp_path / "judging.md"
    filled.write_text("- #1 0.95-0.97 a b (sim 0.960): y\n", encoding="utf-8")

    def no_db():
        raise AssertionError("must stop before touching the database")

    monkeypatch.setattr(ns, "get_settings", no_db)
    assert ns.main([str(tmp_path)]) == 1
    assert filled.read_text(encoding="utf-8") == "- #1 0.95-0.97 a b (sim 0.960): y\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["judging.md"]


def test_similarity_exactly_at_cutoff_is_marked(engine):
    # All values are powers of two, so the cosine is exactly 0.5 (== cutoff) in float32 and 64.
    exact = [0.5, 0.5, 0.5, 0.5] + [0.0] * (EMBEDDING_DIM - 4)
    first = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    toks = seed(engine, "scene-a", "CAM_FRONT", [first, exact])
    assert mark_near_duplicates(engine, {"scene-a"}, 0.5) == {toks[1]}
    assert mark_near_duplicates(engine, {"scene-a"}, 0.5000001) == set()
