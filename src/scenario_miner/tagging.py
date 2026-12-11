"""Compute rule tags for every sample and store them (with the ego states they used)."""

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from scenario_miner.db import EgoStateRow, Frame, FrameSimilarity, Sample, Tag
from scenario_miner.tags.context import build_contexts
from scenario_miner.tags.rules import RULES
from scenario_miner.tags.thresholds import RULES_VERSION

log = logging.getLogger(__name__)


def frame_similarities(engine: Engine) -> list[dict]:
    """Cosine of each embedded frame with the previous keyframe of the same camera and scene."""
    groups: dict[tuple[str, str], list[tuple[int, str, np.ndarray]]] = {}
    with Session(engine) as session:
        query = (
            select(Frame.token, Frame.channel, Frame.timestamp, Frame.embedding, Sample.scene_token)
            .join(Sample, Sample.token == Frame.sample_token)
            .where(Frame.embedding.is_not(None))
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


def run_tagging(engine: Engine, data_root: Path) -> dict[str, int]:
    """Rebuild ego_states and all source='rules' tags in one transaction; return tag -> count."""
    contexts = build_contexts(engine, data_root)
    no_heading = sum(not c.has_heading for c in contexts)
    if no_heading:
        log.warning(
            "%d samples have no ego heading; run `scenario-miner ingest` first", no_heading
        )
    counts = {name: 0 for name in RULES}
    tag_rows = []
    for ctx in contexts:
        for name, rule in RULES.items():
            detail = rule(ctx)
            if detail is not None:
                counts[name] += 1
                tag_rows.append(
                    {
                        "sample_token": ctx.sample_token,
                        "tag": name,
                        "source": "rules",
                        "version": RULES_VERSION,
                        "detail": detail,
                    }
                )
    sim_rows = frame_similarities(engine)
    ego_rows = [asdict(c.ego) for c in contexts]
    with engine.begin() as conn:
        if ego_rows:
            stmt = insert(EgoStateRow)
            stmt = stmt.on_conflict_do_update(
                index_elements=["sample_token"],
                set_={c: stmt.excluded[c] for c in ego_rows[0] if c != "sample_token"},
            )
            conn.execute(stmt, ego_rows)
        conn.execute(delete(Tag).where(Tag.source == "rules"))
        if tag_rows:
            conn.execute(insert(Tag), tag_rows)
        conn.execute(delete(FrameSimilarity))
        if sim_rows:
            conn.execute(insert(FrameSimilarity), sim_rows)
    return counts
