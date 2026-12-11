import pytest
from sqlalchemy.orm import Session

from scenario_miner.coverage import coverage_report, tag_counts
from scenario_miner.db import EgoStateRow, FrameSimilarity, Tag
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables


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
        "total_samples", "tags", "by_scene", "cooccurrence", "can", "redundancy",
    }  # fmt: skip
    total = rep["total_samples"]
    assert total == 4
    assert rep["tags"] == tag_counts(seeded)
    for t in rep["tags"]:
        assert t["share"] == pytest.approx(t["samples"] / total)
    assert [t["tag"] for t in rep["tags"]] == ["a", "b"]
    assert rep["by_scene"] == {"scene-0001": {"a": 2, "b": 1}}
    assert rep["cooccurrence"]["a"] == {"a": 2, "b": 1}
    assert rep["can"] == {"with": 1, "without": 3}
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


def test_coverage_empty_database(engine):
    rep = coverage_report(engine)
    assert rep["total_samples"] == 0 and rep["tags"] == []
    assert rep["can"] == {"with": 0, "without": 0}
    assert rep["redundancy"]["quantiles"] == {"p50": None, "p90": None, "p99": None}
