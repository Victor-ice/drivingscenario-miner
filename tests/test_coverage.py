import pytest
from sqlalchemy.orm import Session

from scenario_miner.coverage import coverage_report, tag_counts
from scenario_miner.db import EgoStateRow, FrameSimilarity, Tag
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.tags.rules import RULES


@pytest.fixture
def seeded(engine, dataset_root):
    ingest(engine, load_tables(dataset_root, "v1.0-mini"))
    with Session(engine) as s:
        for sample, tag in [("sample-1-1", "a"), ("sample-1-1", "b"), ("sample-1-2", "a")]:
            s.add(Tag(sample_token=sample, tag=tag, source="rules", version="t"))
        s.add(EgoStateRow(sample_token="sample-1-1", has_can=True))
        s.add(EgoStateRow(sample_token="sample-1-2", has_can=False))
        s.commit()
    return engine


def test_coverage_shape(seeded):
    rep = coverage_report(seeded)
    assert set(rep) == {
        "total_samples", "tags", "by_scene", "cooccurrence", "can", "snapshot", "redundancy",
    }  # fmt: skip
    total = rep["total_samples"]
    assert total == 4
    assert rep["tags"] == tag_counts(seeded)
    for t in rep["tags"]:
        assert t["share"] == pytest.approx(t["samples"] / total)
    hits = {t["tag"]: t["samples"] for t in rep["tags"] if t["samples"]}
    assert hits == {"a": 2, "b": 1}
    assert {k: v for k, v in rep["by_scene"]["scene-0001"].items() if v} == {"a": 2, "b": 1}
    assert {k: v for k, v in rep["cooccurrence"]["a"].items() if v} == {"a": 2, "b": 1}
    assert rep["can"] == {"with": 1, "without": 3}
    assert rep["snapshot"] is None
    assert rep["redundancy"]["pairs"] == 0


def test_redundancy_quantiles(seeded):
    from sqlalchemy import select

    from scenario_miner.db import Frame

    with Session(seeded) as s:
        toks = list(s.scalars(select(Frame.token).order_by(Frame.token)))
        for i, c in enumerate([0.5, 0.9, 0.96, 0.99]):
            s.add(FrameSimilarity(frame_token=toks[i + 1], prev_frame_token=toks[i], cosine=c))
        s.commit()
    red = coverage_report(seeded)["redundancy"]
    assert red["pairs"] == 4 and red["above_0_95"] == 2
    q = red["quantiles"]
    assert q["p50"] == pytest.approx(0.93)
    assert q["p90"] == pytest.approx(0.981)
    assert q["p99"] == pytest.approx(0.9891)


def test_rule_tags_without_hits_are_listed_with_zero(seeded):
    # rain and congestion have 0 hits on mini under rules-v2: the report must say 0, not omit them
    rep = coverage_report(seeded)
    counts = {t["tag"]: t for t in rep["tags"]}
    assert set(RULES) <= set(counts)
    assert counts["rain"] == {"tag": "rain", "samples": 0, "share": 0.0}
    assert counts["a"]["samples"] == 2  # tags in the table but not in RULES are kept too
    assert [t["tag"] for t in tag_counts(seeded)] == sorted(set(RULES) | {"a", "b"})
    for scene in rep["by_scene"].values():
        assert set(scene) == set(counts)
    assert rep["by_scene"]["scene-0002"]["a"] == 0  # a scene with no tags still shows up
    assert rep["cooccurrence"]["rain"]["rain"] == 0
    assert set(rep["cooccurrence"]) == set(counts)


def test_redundancy_histogram(seeded):
    from sqlalchemy import select

    from scenario_miner.db import Frame

    with Session(seeded) as s:
        toks = list(s.scalars(select(Frame.token).order_by(Frame.token)))
        for i, c in enumerate([0.5, 0.905, 0.955, 0.957, 0.999, 1.0]):
            s.add(FrameSimilarity(frame_token=toks[i + 1], prev_frame_token=toks[i], cosine=c))
        s.commit()
    hist = coverage_report(seeded)["redundancy"]["histogram"]
    assert hist["below"] == 1  # below the first bin
    bins = {b["from"]: b["pairs"] for b in hist["bins"]}
    assert len(bins) == 20 and min(bins) == 0.8
    assert bins[0.9] == 1 and bins[0.95] == 2 and bins[0.99] == 2  # 1.0 goes in the last bin
    assert sum(bins.values()) + hist["below"] == 6


def test_coverage_empty_database(engine):
    rep = coverage_report(engine)
    assert rep["total_samples"] == 0
    assert {t["tag"] for t in rep["tags"]} == set(RULES)
    assert all(t["samples"] == 0 and t["share"] == 0.0 for t in rep["tags"])
    assert rep["can"] == {"with": 0, "without": 0}
    assert rep["redundancy"]["quantiles"] == {"p50": None, "p90": None, "p99": None}
    assert rep["redundancy"]["histogram"]["below"] == 0
    assert all(b["pairs"] == 0 for b in rep["redundancy"]["histogram"]["bins"])
