"""Near-duplicate marking: a later frame that adds nothing over the last kept frame is marked.

Frames are marked, never removed. This module only reads: the caller decides what to do with
the returned tokens (a pipeline task passes them to create_snapshot).
"""

import numpy as np
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from scenario_miner.db import Frame, Sample, Scene

# Provisional until the owner has judged the sheets from scripts/near_dup_sheets.py.
NEAR_DUP_CUTOFF: float = 0.95


def mark_near_duplicates(engine: Engine, scene_names: set[str], cutoff: float) -> set[str]:
    """Tokens of frames marked as near-duplicates, per (scene, camera) in timestamp order.

    The first frame is kept. Each later frame is marked when its cosine with the last KEPT frame
    is >= cutoff (so slow drift does not chain); otherwise it becomes the new last kept frame.
    Frames without an embedding are skipped.
    """
    groups: dict[tuple[str, str], list[tuple[int, str, np.ndarray]]] = {}
    with Session(engine) as session:
        query = (
            select(Frame.token, Frame.channel, Frame.timestamp, Frame.embedding, Sample.scene_token)
            .join(Sample, Sample.token == Frame.sample_token)
            .join(Scene, Scene.token == Sample.scene_token)
            .where(Frame.embedding.is_not(None), Scene.name.in_(scene_names))
        )
        for token, channel, ts, emb, scene in session.execute(query):
            vec = np.asarray(emb, float)
            norm = float(np.linalg.norm(vec))
            groups.setdefault((scene, channel), []).append((ts, token, vec / norm if norm else vec))
    marked: set[str] = set()
    for frames in groups.values():
        frames.sort(key=lambda f: (f[0], f[1]))
        kept = frames[0][2]
        for _, token, vec in frames[1:]:
            if float(kept @ vec) >= cutoff:
                marked.add(token)
            else:
                kept = vec
    return marked
