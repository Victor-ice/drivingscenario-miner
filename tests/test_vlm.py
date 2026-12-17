import json
import re
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from scenario_miner import vlm
from scenario_miner.db import Frame, Sample, Scene, Tag, VlmAnswer
from scenario_miner.vlm import (
    PROMPT,
    VISUAL_TAGS,
    FakeVlm,
    get_vlm,
    parse_answer,
    prompt_hash,
    run_vlm_tagging,
    vlm_version,
)

ALL_NO = {tag: "no" for tag in VISUAL_TAGS}


def reply(**yes: str) -> str:
    return json.dumps({**ALL_NO, **yes})


def seed(engine, n: int = 3) -> None:
    with Session(engine) as s:
        s.add(Scene(token="sc", name="scene-0001", description="d", location="x", n_samples=n))
        s.flush()
        for i in range(n):
            s.add(Sample(token=f"s{i}", scene_token="sc", timestamp=i, ego_x=0, ego_y=0, ego_z=0))
            s.flush()
            s.add(
                Frame(
                    token=f"f{i}",
                    sample_token=f"s{i}",
                    channel="CAM_FRONT",
                    filename=f"samples/CAM_FRONT/{i}.jpg",
                    timestamp=i,
                    width=1,
                    height=1,
                )
            )
            s.add(
                Frame(
                    token=f"b{i}",
                    sample_token=f"s{i}",
                    channel="CAM_BACK",
                    filename=f"samples/CAM_BACK/{i}.jpg",
                    timestamp=i,
                    width=1,
                    height=1,
                )
            )
        s.commit()


def test_visual_tags_and_prompt():
    assert VISUAL_TAGS == (
        "night",
        "rain",
        "at_intersection",
        "pedestrian_in_path",
        "pedestrian_on_crosswalk",
        "cyclist",
        "congestion",
        "first_in_line",
    )
    for tag in VISUAL_TAGS:
        assert tag in PROMPT
    assert re.fullmatch(r"[0-9a-f]{8}", prompt_hash())


def test_parse_plain_fenced_and_prose():
    text = reply(night="yes", rain="YES")
    expected = {tag: tag in ("night", "rain") for tag in VISUAL_TAGS}
    assert parse_answer(text) == expected
    assert parse_answer(f"```json\n{text}\n```") == expected
    assert parse_answer(f"Sure! Here you go: {text}\nHope that helps.") == expected


def test_parse_rejects_bad_answers():
    missing = {tag: "no" for tag in VISUAL_TAGS[1:]}
    assert parse_answer(json.dumps(missing)) is None
    assert parse_answer(reply(night="maybe")) is None
    assert parse_answer(reply(night=True)) is None
    assert parse_answer("no json here") is None
    assert parse_answer("") is None
    assert parse_answer("[1, 2]") is None


def test_version_format():
    model = FakeVlm([reply()], name="tiny/model", revision="0123456789abcdef")
    assert vlm_version(model) == f"tiny/model@01234567+p{prompt_hash()}"


def test_get_vlm_without_real_model_raises_clear_error(monkeypatch):
    monkeypatch.delenv("VLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="VLM"):
        get_vlm()


def test_run_writes_answers_and_only_vlm_tags(engine, tmp_path: Path):
    seed(engine, 2)
    with Session(engine) as s:
        s.add(Tag(sample_token="s0", tag="night", source="rules", version="rules-v2", detail={}))
        s.add(Tag(sample_token="s0", tag="night", source="vlm", version="old", detail={}))
        s.add(Tag(sample_token="s0", tag="cyclist", source="vlm", version="old", detail={}))
        s.commit()
    model = FakeVlm([reply(night="yes", rain="yes"), reply()])
    result = run_vlm_tagging(engine, model, tmp_path)
    assert (result.answered, result.skipped_existing, result.unparseable) == (2, 0, 0)
    version = vlm_version(model)
    with Session(engine) as s:
        answers = {a.sample_token: a for a in s.scalars(select(VlmAnswer))}
        assert set(answers) == {"s0", "s1"}
        assert answers["s0"].ok and answers["s0"].version == version
        assert answers["s0"].answers["night"] is True
        vlm_rows = s.scalars(select(Tag).where(Tag.source == "vlm")).all()
        assert sorted((t.sample_token, t.tag) for t in vlm_rows) == [
            ("s0", "night"),
            ("s0", "rain"),
        ]
        assert all(t.version == version and "raw" in t.detail for t in vlm_rows)
        rules = s.scalars(select(Tag).where(Tag.source == "rules")).all()
        assert [(t.sample_token, t.tag, t.version) for t in rules] == [("s0", "night", "rules-v2")]
    # only front-camera keyframes were shown to the model
    assert [p.name for p, _ in model.calls] == ["0.jpg", "1.jpg"]
    assert all(p.parent.name == "CAM_FRONT" for p, _ in model.calls)
    assert all(prompt == PROMPT for _, prompt in model.calls)


def test_second_run_skips_answered(engine, tmp_path: Path):
    seed(engine)
    model = FakeVlm([reply(night="yes")] * 3)
    first = run_vlm_tagging(engine, model, tmp_path)
    second = run_vlm_tagging(engine, model, tmp_path)
    assert first.answered == 3
    assert (second.answered, second.skipped_existing) == (0, 3)
    assert len(model.calls) == 3


def test_new_version_coexists(engine, tmp_path: Path):
    seed(engine, 1)
    run_vlm_tagging(engine, FakeVlm([reply(night="yes")], revision="aaaaaaaa1"), tmp_path)
    run_vlm_tagging(engine, FakeVlm([reply(rain="yes")], revision="bbbbbbbb1"), tmp_path)
    with Session(engine) as s:
        assert len(s.scalars(select(VlmAnswer)).all()) == 2
        rows = s.scalars(select(Tag).where(Tag.source == "vlm")).all()
        assert [t.tag for t in rows] == ["rain"]  # the newer answer replaced the old rows


def test_retry_once_then_store_not_ok(engine, tmp_path: Path):
    seed(engine, 2)
    # s0: garbage twice -> not ok; s1: garbage then valid -> ok after the retry
    model = FakeVlm(["garbage", "still garbage", "oops", reply(cyclist="yes")])
    result = run_vlm_tagging(engine, model, tmp_path)
    assert (result.answered, result.unparseable) == (1, 1)
    assert len(model.calls) == 4
    with Session(engine) as s:
        a0 = s.get(VlmAnswer, ("s0", vlm_version(model)))
        assert a0.ok is False and a0.answers is None and a0.raw == "still garbage"
        assert s.get(VlmAnswer, ("s1", vlm_version(model))).ok is True
        tags = s.scalars(select(Tag).where(Tag.source == "vlm")).all()
        assert [(t.sample_token, t.tag) for t in tags] == [("s1", "cyclist")]


def test_failed_answer_is_retried_on_next_run(engine, tmp_path: Path):
    seed(engine, 1)
    run_vlm_tagging(engine, FakeVlm(["x", "y"]), tmp_path)
    result = run_vlm_tagging(engine, FakeVlm([reply(night="yes")]), tmp_path)
    assert (result.answered, result.skipped_existing) == (1, 0)
    with Session(engine) as s:
        assert s.get(VlmAnswer, ("s0", vlm_version(FakeVlm([])))).ok is True


def test_limit(engine, tmp_path: Path):
    seed(engine, 3)
    model = FakeVlm([reply()] * 3)
    result = run_vlm_tagging(engine, model, tmp_path, limit=2)
    assert result.answered == 2
    assert len(model.calls) == 2
    again = run_vlm_tagging(engine, model, tmp_path, limit=2)
    assert (again.answered, again.skipped_existing) == (1, 2)


def test_coverage_ignores_vlm_rows(engine, tmp_path: Path):
    from scenario_miner.coverage import tag_counts

    seed(engine, 1)
    run_vlm_tagging(engine, FakeVlm([reply(night="yes", cyclist="yes")]), tmp_path)
    assert all(row["samples"] == 0 for row in tag_counts(engine))


def test_module_import_needs_no_ml_libraries():
    assert not hasattr(vlm, "torch") and not hasattr(vlm, "transformers")


def test_prompt_template_is_neutral():
    # a filled-in example (e.g. all "no") would bias small models toward copying it
    assert parse_answer(PROMPT) is None
    assert '"night": "no"' not in PROMPT and '"night": "yes"' not in PROMPT
