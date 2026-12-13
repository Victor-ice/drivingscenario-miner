"""Compute rule tags for every sample and store them (with the ego states they used)."""

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from scenario_miner.db import (
    EgoStateRow,
    Frame,
    FrameSimilarity,
    ProcessedStep,
    Sample,
    Scene,
    Tag,
)
from scenario_miner.tags.context import SampleContext, build_contexts
from scenario_miner.tags.rules import RULES
from scenario_miner.tags.thresholds import RULES_VERSION

log = logging.getLogger(__name__)


def frame_similarities(engine: Engine, scene_names: set[str] | None = None) -> list[dict]:
    """Cosine of each embedded frame with the previous keyframe of the same camera and scene
    (only for scene_names if given)."""
    groups: dict[tuple[str, str], list[tuple[int, str, np.ndarray]]] = {}
    with Session(engine) as session:
        query = (
            select(Frame.token, Frame.channel, Frame.timestamp, Frame.embedding, Sample.scene_token)
            .join(Sample, Sample.token == Frame.sample_token)
            .where(Frame.embedding.is_not(None))
        )
        if scene_names is not None:
            query = query.join(Scene, Scene.token == Sample.scene_token).where(
                Scene.name.in_(scene_names)
            )
        for token, channel, ts, emb, scene in session.execute(query):
            groups.setdefault((scene, channel), []).append((ts, token, np.asarray(emb, float)))
    rows = []
    for frames in groups.values():
        frames.sort(key=lambda f: (f[0], f[1]))
        for (_, prev_tok, prev), (_, tok, cur) in zip(frames, frames[1:], strict=False):
            denom = float(np.linalg.norm(prev) * np.linalg.norm(cur))
            cos = float(prev @ cur) / denom if denom else 0.0
            rows.append(
                {
                    "frame_token": tok,
                    "prev_frame_token": prev_tok,
                    "cosine": max(-1.0, min(1.0, cos)),
                }
            )
    return rows


def compute_tag_rows(contexts: list[SampleContext]) -> list[dict]:
    """Apply every rule to every context (pure); one row per tag that fires."""
    rows = []
    for ctx in contexts:
        for name, rule in RULES.items():
            detail = rule(ctx)
            if detail is not None:
                rows.append(
                    {
                        "sample_token": ctx.sample_token,
                        "tag": name,
                        "source": "rules",
                        "version": RULES_VERSION,
                        "detail": detail,
                    }
                )
    return rows


def pending_tag_scenes(engine: Engine, scene_names: set[str]) -> set[str]:
    """Scenes among scene_names with no 'tag' step recorded at the current RULES_VERSION."""
    with Session(engine) as session:
        done = set(
            session.scalars(
                select(ProcessedStep.scene_name).where(
                    ProcessedStep.step == "tag", ProcessedStep.version == RULES_VERSION
                )
            )
        )
    return set(scene_names) - done


def run_tagging(
    engine: Engine, data_root: Path, scene_names: set[str] | None = None
) -> dict[str, int]:
    """Rebuild ego_states, source='rules' tags and frame similarities in one transaction.

    With scene_names only those scenes' samples and frames are replaced. Returns tag -> count.
    """
    contexts = build_contexts(engine, data_root, scene_names)
    no_heading = sum(not c.has_heading for c in contexts)
    if no_heading:
        log.warning("%d samples have no ego heading; run `scenario-miner ingest` first", no_heading)
    tag_rows = compute_tag_rows(contexts)
    counts = {name: 0 for name in RULES}
    for row in tag_rows:
        counts[row["tag"]] += 1
    sim_rows = frame_similarities(engine, scene_names)
    ego_rows = [asdict(c.ego) for c in contexts]
    with engine.begin() as conn:
        scene_query = select(Scene.name)
        sample_query = select(Sample.token)
        if scene_names is not None:
            scene_query = scene_query.where(Scene.name.in_(scene_names))
            sample_query = sample_query.join(Scene, Scene.token == Sample.scene_token).where(
                Scene.name.in_(scene_names)
            )
        done_scenes = list(conn.execute(scene_query).scalars())
        if ego_rows:
            stmt = insert(EgoStateRow)
            stmt = stmt.on_conflict_do_update(
                index_elements=["sample_token"],
                set_={c: stmt.excluded[c] for c in ego_rows[0] if c != "sample_token"},
            )
            conn.execute(stmt, ego_rows)
        tag_delete = delete(Tag).where(Tag.source == "rules")
        sim_delete = delete(FrameSimilarity)
        if scene_names is not None:
            tag_delete = tag_delete.where(Tag.sample_token.in_(sample_query))
            sim_delete = sim_delete.where(
                FrameSimilarity.frame_token.in_(
                    select(Frame.token).where(Frame.sample_token.in_(sample_query))
                )
            )
        conn.execute(tag_delete)
        if tag_rows:
            conn.execute(insert(Tag), tag_rows)
        conn.execute(sim_delete)
        if sim_rows:
            conn.execute(insert(FrameSimilarity), sim_rows)
        if done_scenes:
            step = insert(ProcessedStep).values(
                [{"scene_name": n, "step": "tag", "version": RULES_VERSION} for n in done_scenes]
            )
            conn.execute(
                step.on_conflict_do_update(
                    index_elements=["scene_name", "step", "version"],
                    set_={"done_at": func.now()},
                )
            )
    return counts
