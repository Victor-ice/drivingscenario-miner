"""Fill frames.embedding incrementally."""

import logging
from pathlib import Path

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from scenario_miner.db import Frame
from scenario_miner.embedder import Embedder

log = logging.getLogger(__name__)


def _embed_batch(
    embedder: Embedder, data_root: Path, batch: list[tuple[str, str]]
) -> list[tuple[str, list[float]]]:
    """Embed one batch; frames whose image is missing/unreadable are skipped with a warning."""
    paths = [data_root / filename for _, filename in batch]
    try:
        vectors = embedder.embed_images(paths)
        return [(token, vec.tolist()) for (token, _), vec in zip(batch, vectors, strict=True)]
    except OSError:
        pass
    # Something in the batch is bad: retry frame by frame to isolate it.
    done = []
    for (token, _), path in zip(batch, paths, strict=True):
        try:
            done.append((token, embedder.embed_images([path])[0].tolist()))
        except OSError as exc:
            log.warning("skipping frame %s: cannot read %s (%s)", token, path, exc)
    return done


def index_frames(
    engine: Engine,
    embedder: Embedder,
    data_root: Path,
    batch_size: int = 32,
    reindex: bool = False,
) -> int:
    """Embed frames (only those without an embedding unless reindex); return count embedded."""
    query = select(Frame.token, Frame.filename).order_by(Frame.token)
    if not reindex:
        query = query.where(Frame.embedding.is_(None))
    with Session(engine) as session:
        todo = [(row.token, row.filename) for row in session.execute(query)]

    embedded = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        results = _embed_batch(embedder, data_root, batch)
        with Session(engine) as session:
            for token, vec in results:
                session.execute(update(Frame).where(Frame.token == token).values(embedding=vec))
            session.commit()
        embedded += len(results)
        log.info("embedded %d/%d", min(start + batch_size, len(todo)), len(todo))
    return embedded
