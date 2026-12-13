"""Fill frames.embedding incrementally, reusing a content-addressed embedding cache."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from scenario_miner.db import EmbeddingCache, Frame
from scenario_miner.embedder import Embedder

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexResult:
    computed: int
    cached: int

    @property
    def total(self) -> int:
        return self.computed + self.cached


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


def _hash_frames(data_root: Path, todo: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """(token, filename, sha256 of image bytes); unreadable images are skipped with a warning."""
    hashed = []
    for token, filename in todo:
        path = data_root / filename
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            log.warning("skipping frame %s: cannot read %s (%s)", token, path, exc)
            continue
        hashed.append((token, filename, digest))
    return hashed


def _cache_lookup(session: Session, identity: str, hashes: list[str]) -> dict[str, list[float]]:
    rows = session.execute(
        select(EmbeddingCache.content_hash, EmbeddingCache.embedding).where(
            EmbeddingCache.embedder == identity, EmbeddingCache.content_hash.in_(hashes)
        )
    )
    return {row.content_hash: list(row.embedding) for row in rows}


def index_frames(
    engine: Engine,
    embedder: Embedder,
    data_root: Path,
    batch_size: int = 32,
    reindex: bool = False,
    use_cache: bool = True,
) -> IndexResult:
    """Embed frames (only those without an embedding unless reindex).

    Cache key = SHA-256 of the image bytes + embedder identity. Misses are embedded and
    written to the cache in the same transaction as the frame embeddings. use_cache=False
    recomputes everything but still refreshes the cache.
    """
    query = select(Frame.token, Frame.filename).order_by(Frame.token)
    if not reindex:
        query = query.where(Frame.embedding.is_(None))
    with Session(engine) as session:
        todo = [(row.token, row.filename) for row in session.execute(query)]

    computed = cached = 0
    for start in range(0, len(todo), batch_size):
        hashed = _hash_frames(data_root, todo[start : start + batch_size])
        digest_of = {token: digest for token, _, digest in hashed}
        with Session(engine) as session:
            hits = (
                _cache_lookup(session, embedder.identity, list({d for *_, d in hashed}))
                if use_cache
                else {}
            )
            misses = [(token, filename) for token, filename, d in hashed if d not in hits]
            results = _embed_batch(embedder, data_root, misses) if misses else []
            for token, _, digest in hashed:
                if digest in hits:
                    vec = hits[digest]
                    session.execute(update(Frame).where(Frame.token == token).values(embedding=vec))
            fresh: dict[str, list[float]] = {}
            for token, vec in results:
                session.execute(update(Frame).where(Frame.token == token).values(embedding=vec))
                fresh[digest_of[token]] = vec
            if fresh:
                session.execute(
                    insert(EmbeddingCache)
                    .values(
                        [
                            {"content_hash": d, "embedder": embedder.identity, "embedding": v}
                            for d, v in fresh.items()
                        ]
                    )
                    .on_conflict_do_nothing()
                )
            session.commit()
        computed += len(results)
        cached += sum(1 for _, _, d in hashed if d in hits)
        log.info("embedded %d/%d", min(start + batch_size, len(todo)), len(todo))
    return IndexResult(computed=computed, cached=cached)
