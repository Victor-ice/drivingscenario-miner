"""Compute rule tags for every sample and store them (with the ego states they used)."""

import logging
from dataclasses import asdict
from pathlib import Path

from sqlalchemy import Engine, delete
from sqlalchemy.dialects.postgresql import insert

from scenario_miner.db import EgoStateRow, Tag
from scenario_miner.tags.context import build_contexts
from scenario_miner.tags.rules import RULES
from scenario_miner.tags.thresholds import RULES_VERSION

log = logging.getLogger(__name__)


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
    return counts
