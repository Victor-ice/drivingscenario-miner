import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from scenario_miner.db import Frame, Tag
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.search import browse_frames, search_frames


@pytest.fixture
def ingested(engine, dataset_root):
    ingest(engine, load_tables(dataset_root, "v1.0-mini"))
    return engine


@pytest.fixture
def indexed(ingested, dataset_root):
    index_frames(ingested, HashEmbedder(), dataset_root)
    return ingested


def _stored_vec(engine, token):
    with Session(engine) as s:
        return np.array(s.scalars(select(Frame.embedding).where(Frame.token == token)).one())


def test_exact_match_ranks_first(indexed):
    with Session(indexed) as s:
        frame = s.scalars(select(Frame).order_by(Frame.token)).first()
    hits = search_frames(indexed, _stored_vec(indexed, frame.token), limit=5)
    assert hits[0].frame_token == frame.token
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[0].image_url == f"/frames/{frame.token}/image"


def test_scores_descending(indexed):
    hits = search_frames(indexed, HashEmbedder().embed_text("night"), limit=8)
    scores = [h.score for h in hits]
    assert len(hits) == 8
    assert scores == sorted(scores, reverse=True)


def test_channel_filter_and_limit(indexed):
    hits = search_frames(indexed, HashEmbedder().embed_text("car"), limit=4, channel="CAM_FRONT")
    assert len(hits) == 4
    assert {h.channel for h in hits} == {"CAM_FRONT"}


def test_object_counts(indexed):
    hits = search_frames(indexed, HashEmbedder().embed_text("car"), limit=8)
    with Session(indexed) as s:
        sample_of = dict(s.execute(select(Frame.token, Frame.sample_token)).all())
    annotated = [h for h in hits if sample_of[h.frame_token] == "sample-1-1"]
    others = [h for h in hits if sample_of[h.frame_token] != "sample-1-1"]
    assert annotated and others
    for h in annotated:
        assert h.object_counts == {"vehicle": 3, "pedestrian": 1, "movable_object": 1}
        assert h.scene_name == "scene-0001"
    for h in others:
        assert h.object_counts == {}


def test_no_embeddings_returns_empty(ingested):
    assert search_frames(ingested, HashEmbedder().embed_text("night"), limit=5) == []


def test_search_requires_all_tags(indexed):
    with Session(indexed) as s:
        for sample, tag in [("sample-1-1", "a"), ("sample-1-1", "b"), ("sample-1-2", "a")]:
            s.add(Tag(sample_token=sample, tag=tag, source="rules", version="t"))
        s.commit()
        sample_of = dict(s.execute(select(Frame.token, Frame.sample_token)).all())
    vec = HashEmbedder().embed_text("car")
    both = search_frames(indexed, vec, limit=20, tags=["a", "b"])
    assert both and {sample_of[h.frame_token] for h in both} == {"sample-1-1"}
    assert all(h.tags == ["a", "b"] for h in both)
    one = search_frames(indexed, vec, limit=20, tags=["a"])
    assert {sample_of[h.frame_token] for h in one} == {"sample-1-1", "sample-1-2"}
    browsed = browse_frames(indexed, ["a"], limit=50)
    assert {sample_of[h.frame_token] for h in browsed} == {"sample-1-1", "sample-1-2"}
    assert all(h.score is None for h in browsed)
    keys = [(h.scene_name, h.timestamp) for h in browsed]
    assert keys == sorted(keys)
    assert [h.frame_token for h in search_frames(indexed, vec, limit=20, tags=["a", "a"])] == [
        h.frame_token for h in one
    ]
    assert [h.frame_token for h in browse_frames(indexed, ["a", "a"], limit=50)] == [
        h.frame_token for h in browsed
    ]
