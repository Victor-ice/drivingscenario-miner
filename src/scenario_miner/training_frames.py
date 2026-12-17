"""Front-camera training frames (keyframes and sweeps) with CLIP vectors from the cache.

Kept in their own table so search, coverage, snapshots and week 1-3 counts never see sweeps.
The embedding helpers mirror `index.py` on purpose (that file is fingerprinted by snapshots).
"""

import bisect
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from scenario_miner.db import EmbeddingCache, TrainingFrame
from scenario_miner.embedder import Embedder
from scenario_miner.index import IndexResult

log = logging.getLogger(__name__)

FRONT_CHANNEL = "CAM_FRONT"


@dataclass(frozen=True)
class TrainingFrameRow:
    token: str
    scene_name: str
    timestamp: int
    filename: str
    is_key_frame: bool
    nearest_sample_token: str


def _load(table_dir: Path, name: str) -> list[dict]:
    with (table_dir / f"{name}.json").open() as f:
        return json.load(f)


def load_front_frame_rows(
    root: Path, version: str, scene_names: set[str]
) -> list[TrainingFrameRow]:
    """CAM_FRONT keyframes and sweeps of the given scenes, each with its nearest keyframe sample."""
    table_dir = Path(root) / version
    scene_name = {s["token"]: s["name"] for s in _load(table_dir, "scene")}
    channel_of_sensor = {s["token"]: s["channel"] for s in _load(table_dir, "sensor")}
    channel_of_calib = {
        c["token"]: channel_of_sensor[c["sensor_token"]]
        for c in _load(table_dir, "calibrated_sensor")
    }
    # per scene: keyframe samples sorted by time
    sample_scene: dict[str, str] = {}
    keyframes: dict[str, list[tuple[int, str]]] = {}
    for sample in _load(table_dir, "sample"):
        name = scene_name[sample["scene_token"]]
        if name not in scene_names:
            continue
        sample_scene[sample["token"]] = name
        keyframes.setdefault(name, []).append((sample["timestamp"], sample["token"]))
    for pairs in keyframes.values():
        pairs.sort()
    times = {name: [t for t, _ in pairs] for name, pairs in keyframes.items()}

    def nearest(name: str, ts: int) -> str:
        pairs, stamps = keyframes[name], times[name]
        i = bisect.bisect_left(stamps, ts)
        candidates = pairs[max(i - 1, 0) : i + 1]
        return min(candidates, key=lambda p: (abs(p[0] - ts), p[0]))[1]

    rows = []
    for sd in _load(table_dir, "sample_data"):
        if channel_of_calib.get(sd["calibrated_sensor_token"]) != FRONT_CHANNEL:
            continue
        name = sample_scene.get(sd["sample_token"])
        if name is None:
            continue
        rows.append(
            TrainingFrameRow(
                token=sd["token"],
                scene_name=name,
                timestamp=sd["timestamp"],
                filename=sd["filename"],
                is_key_frame=bool(sd["is_key_frame"]),
                nearest_sample_token=nearest(name, sd["timestamp"]),
            )
        )
    rows.sort(key=lambda r: (r.scene_name, r.timestamp, r.token))
    return rows


def sync_training_frames(engine: Engine, rows: list[TrainingFrameRow]) -> int:
    """Upsert rows; existing embedding, label and CAN columns are never touched."""
    if not rows:
        return 0
    values = [
        {
            "token": r.token,
            "scene_name": r.scene_name,
            "timestamp": r.timestamp,
            "filename": r.filename,
            "is_key_frame": r.is_key_frame,
            "nearest_sample_token": r.nearest_sample_token,
        }
        for r in rows
    ]
    with Session(engine) as session:
        stmt = insert(TrainingFrame)
        stmt = stmt.on_conflict_do_update(
            index_elements=[TrainingFrame.token],
            set_={
                col: stmt.excluded[col]
                for col in (
                    "scene_name",
                    "timestamp",
                    "filename",
                    "is_key_frame",
                    "nearest_sample_token",
                )
            },
        )
        for start in range(0, len(values), 1000):
            session.execute(stmt, values[start : start + 1000])
        session.commit()
    return len(rows)


def _embed_batch(
    embedder: Embedder, data_root: Path, batch: list[tuple[str, str]]
) -> list[tuple[str, list[float]]]:
    """Embed one batch; unreadable images are skipped with a warning."""
    paths = [data_root / filename for _, filename in batch]
    try:
        vectors = embedder.embed_images(paths)
        return [(token, vec.tolist()) for (token, _), vec in zip(batch, vectors, strict=True)]
    except OSError:
        pass
    done = []
    for (token, _), path in zip(batch, paths, strict=True):
        try:
            done.append((token, embedder.embed_images([path])[0].tolist()))
        except OSError as exc:
            log.warning("skipping training frame %s: cannot read %s (%s)", token, path, exc)
    return done


def _hash_frames(data_root: Path, todo: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    hashed = []
    for token, filename in todo:
        path = data_root / filename
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            log.warning("skipping training frame %s: cannot read %s (%s)", token, path, exc)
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


def embed_training_frames(
    engine: Engine,
    embedder: Embedder,
    data_root: Path,
    use_cache: bool = True,
    batch_size: int = 32,
) -> IndexResult:
    """Embed training frames that have no vector yet, through the content-addressed cache.

    Same key as `index.index_frames` (SHA-256 of the image bytes + embedder identity), so
    keyframes already embedded in week 3 are cache hits. use_cache=False recomputes
    every missing vector instead of reading the cache; it only adds cache entries that are
    missing and never refreshes existing ones.
    """
    with Session(engine) as session:
        todo = [
            (row.token, row.filename)
            for row in session.execute(
                select(TrainingFrame.token, TrainingFrame.filename)
                .where(TrainingFrame.embedding.is_(None))
                .order_by(TrainingFrame.token)
            )
        ]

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
                    session.execute(
                        update(TrainingFrame)
                        .where(TrainingFrame.token == token)
                        .values(embedding=hits[digest])
                    )
            fresh: dict[str, list[float]] = {}
            for token, vec in results:
                session.execute(
                    update(TrainingFrame).where(TrainingFrame.token == token).values(embedding=vec)
                )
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
        log.info("embedded %d/%d training frames", min(start + batch_size, len(todo)), len(todo))
    return IndexResult(computed=computed, cached=cached)
