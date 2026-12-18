import importlib.util
import json
from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from scenario_miner.cli import app
from scenario_miner.config import get_settings
from scenario_miner.db import Frame, Sample, Scene, Tag, VlmAnswer
from scenario_miner.vlm import VISUAL_TAGS, prompt_hash
from scenario_miner.vlm_report import (
    agreement_with_owner,
    default_version,
    disagreements,
    overall_agreement,
    parse_judging,
    sample_disagreements,
    score_disagreements,
    tag_definitions,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vlm_sheets.py"
V = "m@12345678+pabcdef12"


def answers(**yes: bool) -> dict[str, bool]:
    return {t: yes.get(t, False) for t in VISUAL_TAGS}


def seed(engine, rows: dict[str, tuple[set[str], dict | None]]) -> None:
    """rows: sample -> (rule tags, VLM answers or None for a failed answer)."""
    with Session(engine) as s:
        s.add(Scene(token="sc", name="scene-0001", description="d", location="x", n_samples=9))
        s.flush()
        for i, (sample, (rules, vlm)) in enumerate(rows.items()):
            s.add(Sample(token=sample, scene_token="sc", timestamp=i, ego_x=0, ego_y=0, ego_z=0))
            s.flush()
            s.add(
                Frame(
                    token=f"f-{sample}",
                    sample_token=sample,
                    channel="CAM_FRONT",
                    filename=f"samples/CAM_FRONT/{sample}.jpg",
                    timestamp=i,
                    width=1,
                    height=1,
                )
            )
            for tag in rules:
                s.add(Tag(sample_token=sample, tag=tag, source="rules", version="rules-v2"))
            s.add(
                VlmAnswer(
                    sample_token=sample,
                    version=V,
                    raw="r",
                    answers=vlm,
                    ok=vlm is not None,
                )
            )
        s.commit()


def test_parse_judging_reads_tags_answers_and_ignores_extra_text(tmp_path):
    f = tmp_path / "judging.md"
    f.write_text(
        "# Tag judging\n\nIntro with - #9 x y: y\n\n"
        "## night\n\ny if dark.\n\n"
        "- #1 scene-0001 s0: y\n"
        "- #2 scene-0001 s1: n (it is dusk)\n"
        "- #3 scene-0001 s2 night: ?\n"
        "- #4 scene-0001 s3: yes, clearly\n"
        "- #5 scene-0001 s4:\n\n"
        "## rain\n\n"
        "- #1 scene-0002 s5: N\n",
        encoding="utf-8",
    )
    got = parse_judging(f)
    assert got == {
        "night": [("s0", "y"), ("s1", "n"), ("s2", "?"), ("s3", "y")],
        "rain": [("s5", "n")],
    }


def test_agreement_with_owner_excludes_question_marks_and_failed_answers(engine):
    seed(
        engine,
        {
            "s0": ({"night"}, answers(night=True)),
            "s1": ({"night"}, answers(night=False)),
            "s2": ({"night"}, answers(night=True)),
            "s3": ({"night"}, None),
            "s4": ({"night"}, answers(night=True)),
        },
    )
    judgements = {
        "night": [("s0", "y"), ("s1", "y"), ("s2", "?"), ("s3", "y"), ("s4", "n"), ("zz", "y")],
        "stopped": [("s0", "y")],
    }
    excluded: dict[str, int] = {}
    got = agreement_with_owner(engine, V, judgements, excluded)
    # s0: vlm yes = owner y (agree); s1: vlm no vs y; s4: vlm yes vs n. s2 is ?, s3 failed.
    assert got == {"night": (1, 3)}
    assert excluded == {"night": 2}  # failed answer s3 and the picture with no answer zz


def test_disagreements_lists_each_tag_where_rules_and_vlm_differ(engine):
    seed(
        engine,
        {
            "s0": ({"night"}, answers(night=False)),
            "s1": (set(), answers(rain=True)),
            "s2": ({"cyclist"}, answers(cyclist=True)),
            "s3": ({"night", "stopped"}, None),
        },
    )
    got = disagreements(engine, V)
    assert sorted(got) == [("s0", "night", True, False), ("s1", "rain", False, True)]


def test_overall_agreement_counts_pictures_per_tag(engine):
    seed(
        engine,
        {
            "s0": ({"night"}, answers(night=True)),
            "s1": ({"night"}, answers()),
            "s2": (set(), answers()),
            "s3": (set(), None),
        },
    )
    got = overall_agreement(engine, V)
    assert set(got) == set(VISUAL_TAGS)
    assert got["night"] == (2, 3)
    assert got["rain"] == (3, 3)


def items(counts: dict[str, int]) -> list[tuple[str, str, bool, bool]]:
    return [(f"{t}{i}", t, True, False) for t, n in counts.items() for i in range(n)]


def test_sample_disagreements_is_stratified_by_tag_and_seeded():
    pool = items({"night": 30, "rain": 30, "cyclist": 2, "congestion": 30})
    got = sample_disagreements(pool, n=40, seed=0)
    per_tag = {t: sum(1 for x in got if x[1] == t) for t in {x[1] for x in got}}
    assert len(got) == 40
    assert per_tag["cyclist"] == 2  # a rare tag is fully included
    assert sorted(per_tag.values()) == [2, 12, 13, 13]
    assert sample_disagreements(pool, n=40, seed=0) == got
    assert sample_disagreements(pool, n=40, seed=1) != got
    assert len(set(got)) == 40


def test_sample_disagreements_takes_all_when_fewer_than_n():
    pool = items({"night": 3, "rain": 4})
    assert sorted(sample_disagreements(pool, n=40)) == sorted(pool)


def test_score_disagreements_counts_who_was_right_and_skips_unjudged():
    key = [
        {"sample": "a", "tag": "night", "rules_yes": True, "vlm_yes": False},
        {"sample": "b", "tag": "night", "rules_yes": False, "vlm_yes": True},
        {"sample": "c", "tag": "rain", "rules_yes": True, "vlm_yes": False},
        {"sample": "d", "tag": "rain", "rules_yes": True, "vlm_yes": False},
    ]
    judged = {"night": [("a", "y"), ("b", "y")], "rain": [("c", "n"), ("d", "?")]}
    # a: owner y -> rules right; b: owner y -> vlm right; c: owner n -> vlm right; d excluded
    assert score_disagreements(key, judged) == (3, 1, 2)


def test_tag_definitions_cover_all_eight_tags_from_the_prompt():
    defs = tag_definitions()
    assert set(defs) == set(VISUAL_TAGS)
    assert defs["night"].startswith("it is night")


def test_default_version_uses_settings_without_a_model():
    s = get_settings()
    assert default_version(s) == f"{s.vlm_model}@{s.vlm_revision[:8]}+p{prompt_hash()}"


def load_script():
    spec = importlib.util.spec_from_file_location("vlm_sheets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sheets_script_refuses_to_overwrite_a_judging_file(tmp_path, monkeypatch):
    mod = load_script()
    filled = tmp_path / "judging.md"
    filled.write_text("- #1 scene-0001 abc night: y\n", encoding="utf-8")

    def no_db():
        raise AssertionError("must stop before touching the database")

    monkeypatch.setattr(mod, "get_settings", no_db)
    assert mod.main([str(tmp_path)]) == 1
    assert filled.read_text(encoding="utf-8") == "- #1 scene-0001 abc night: y\n"
    assert [p.name for p in tmp_path.iterdir()] == ["judging.md"]


def test_sheets_script_writes_sheets_judging_and_key_without_labels(engine, tmp_path, monkeypatch):
    seed(
        engine,
        {
            "s0": ({"night"}, answers()),
            "s1": (set(), answers(night=True)),
            "s2": (set(), answers(rain=True)),
            "s3": ({"rain"}, answers(rain=True)),
        },
    )
    root = tmp_path / "root"
    (root / "samples" / "CAM_FRONT").mkdir(parents=True)
    for n in range(4):
        Image.new("RGB", (64, 36), "gray").save(root / "samples" / "CAM_FRONT" / f"s{n}.jpg")
    mod = load_script()
    settings = get_settings()
    monkeypatch.setattr(
        mod,
        "get_settings",
        lambda: settings.model_copy(update={"nuscenes_root": root}),
    )
    monkeypatch.setattr(mod, "make_engine", lambda url: engine)
    out = tmp_path / "out"
    assert mod.main([str(out), "--version", V]) == 0
    assert (out / "night.jpg").exists() and (out / "rain.jpg").exists()
    assert not (out / "cyclist.jpg").exists()
    text = (out / "judging.md").read_text(encoding="utf-8")
    assert (out / "judging.original-blank.md").read_text(encoding="utf-8") == text
    assert "## night" in text and "## rain" in text
    assert "rules" not in text.lower() and "vlm" not in text.lower()
    parsed = parse_judging(out / "judging.md")
    assert sorted(parsed) == ["night", "rain"]
    assert all(a == "?" for v in parsed.values() for _, a in v)
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    assert sorted((k["sample"], k["tag"], k["rules_yes"], k["vlm_yes"]) for k in key) == [
        ("s0", "night", True, False),
        ("s1", "night", False, True),
        ("s2", "rain", False, True),
    ]
    # a second run is refused
    assert mod.main([str(out), "--version", V]) == 1


def test_vlm_report_cli_prints_header_agreement_and_disagreement_score(
    engine, tmp_path, monkeypatch
):
    seed(
        engine,
        {
            "s0": ({"night"}, answers(night=True)),
            "s1": ({"night"}, answers()),
        },
    )
    monkeypatch.setattr("scenario_miner.cli._engine", lambda s: engine)
    week2 = tmp_path / "week2.md"
    week2.write_text("## night\n\n- #1 scene-0001 s0: y\n- #2 scene-0001 s1: y\n", encoding="utf-8")
    vdir = tmp_path / "vlm-check"
    vdir.mkdir()
    (vdir / "judging.md").write_text("## night\n\n- #1 scene-0001 s1 night: y\n", encoding="utf-8")
    (vdir / "key.json").write_text(
        json.dumps([{"sample": "s1", "tag": "night", "rules_yes": True, "vlm_yes": False}]),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "vlm-report",
            "--version",
            V,
            "--week2-judging",
            str(week2),
            "--judging",
            str(vdir / "judging.md"),
        ],
    )
    assert result.exit_code == 0, result.output
    out = result.output
    assert "model m@12345678 · prompt abcdef12 · 2 front pictures" in out
    assert "night 1/2" in out
    assert "rules right 1/1 · VLM right 0/1" in out
