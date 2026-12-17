"""Immutable dataset snapshots and a verify that rebuilds their results from the inputs.

A snapshot records which samples were processed (all ingested so far), with which code
(fingerprint of the result-affecting source files, plus the informational git commit), which
inputs (SHA-256 per group of input files), the rules version, embedder and near-duplicate
cut-off, and a hash of the rule tags. Rows are inserted once and never updated: this module
has no update or delete path.
"""

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from sqlalchemy import Connection, Engine, func, insert, select, text
from sqlalchemy.orm import Session

from scenario_miner.db import (
    Frame,
    Sample,
    Scene,
    Snapshot,
    SnapshotMember,
    SnapshotNearDuplicate,
    Tag,
)
from scenario_miner.drops import get_drop, load_drops
from scenario_miner.embedder import Embedder
from scenario_miner.near_duplicates import mark_near_duplicates
from scenario_miner.tagging import compute_tag_rows
from scenario_miner.tags.context import build_contexts
from scenario_miner.tags.thresholds import RULES_VERSION

# Source files under src/scenario_miner/ whose changes can change results (globs allowed).
CODE_FILES: tuple[str, ...] = (
    "ingest.py",
    "nuscenes.py",
    "can_bus.py",
    "map_expansion.py",
    "geometry.py",
    "tagging.py",
    "near_duplicates.py",
    "index.py",
    "embedder.py",
    "tags/*.py",
)
CAN_MESSAGES = ("vehicle_monitor", "zoe_veh_info")  # the CAN files can_bus.py reads
INPUT_GROUPS = ("metadata", "maps", "can_bus", "cam_front", "images")
EMBEDDING_TOLERANCE = 0.999


@dataclass(frozen=True)
class SnapshotInfo:
    version: int
    drop_name: str
    counts: dict
    git_commit: str
    code_fingerprint: str = ""
    rules_version: str = ""
    embedder: str = ""
    near_dup_cutoff: float = 0.0
    created_at: datetime | None = None


@dataclass
class VerifyResult:
    ok: bool
    lines: list[str] = field(default_factory=list)


# --- code identity ----------------------------------------------------------------------------


def _git_dirs(repo_root: Path) -> list[Path]:
    """The repo's git dir and its common dir (they differ for linked worktrees)."""
    dot = Path(repo_root) / ".git"
    if dot.is_file():
        content = dot.read_text().strip()
        if not content.startswith("gitdir:"):
            return []
        git = Path(content.removeprefix("gitdir:").strip())
        git = git if git.is_absolute() else Path(repo_root) / git
    elif dot.is_dir():
        git = dot
    else:
        return []
    dirs = [git]
    commondir = git / "commondir"
    if commondir.is_file():
        common = Path(commondir.read_text().strip())
        dirs.append(common if common.is_absolute() else git / common)
    return dirs


def _is_sha(value: str) -> bool:
    return len(value) in (40, 64) and all(c in "0123456789abcdef" for c in value)


def read_git_commit(repo_root: Path) -> str:
    """HEAD's commit read straight from .git (loose refs, then packed-refs); no git binary.

    Returns "unknown" when there is no repository or the ref cannot be resolved.
    """
    dirs = _git_dirs(repo_root)
    try:
        head = (dirs[0] / "HEAD").read_text().strip() if dirs else ""
    except OSError:
        return "unknown"
    if not head.startswith("ref:"):
        return head if _is_sha(head) else "unknown"
    ref = head.removeprefix("ref:").strip()
    for git in dirs:
        loose = git / ref
        if loose.is_file():
            sha = loose.read_text().strip()
            if _is_sha(sha):
                return sha
    for git in dirs:
        packed = git / "packed-refs"
        if not packed.is_file():
            continue
        for line in packed.read_text().splitlines():
            if line.startswith(("#", "^")):
                continue
            sha, _, name = line.partition(" ")
            if name.strip() == ref and _is_sha(sha):
                return sha
    return "unknown"


def _code_paths(src_root: Path) -> list[Path]:
    paths: set[Path] = set()
    for pattern in CODE_FILES:
        if any(c in pattern for c in "*?["):
            paths.update(p for p in src_root.glob(pattern) if p.is_file())
        else:
            paths.add(src_root / pattern)  # a missing listed file is an error, not skipped
    return sorted(paths, key=lambda p: p.relative_to(src_root).as_posix())


def code_fingerprint(src_root: Path) -> str:
    """SHA-256 over CODE_FILES (path + content) in sorted order, CRLF normalised to LF."""
    src_root = Path(src_root)
    digest = hashlib.sha256()
    for path in _code_paths(src_root):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.relative_to(src_root).as_posix().encode() + b"\0")
        digest.update(f"{len(data)}\0".encode() + data)
    return digest.hexdigest()


# --- inputs -----------------------------------------------------------------------------------


def _hash_files(data_root: Path, rel_paths: Iterable[str]) -> str:
    """SHA-256 over (path, content) of files in sorted path order; a missing file counts too."""
    digest = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        digest.update(rel.encode() + b"\0")
        path = data_root / rel
        if path.is_file():
            data = path.read_bytes()
            digest.update(f"{len(data)}\0".encode() + data)
        else:
            digest.update(b"missing\0")
    return digest.hexdigest()


def _scene_locations(table_dir: Path, scene_names: set[str]) -> set[str]:
    logs = {r["token"]: r["location"] for r in json.loads((table_dir / "log.json").read_text())}
    scenes = json.loads((table_dir / "scene.json").read_text())
    return {logs[s["log_token"]] for s in scenes if s["name"] in scene_names}


def input_fingerprints(
    data_root: Path,
    version: str,
    scene_names: set[str],
    cam_front: list[str],
    images: list[str],
) -> dict[str, str]:
    """One SHA-256 per input group: metadata (the version's JSON tables), maps (expansion files
    of the scenes' locations), can_bus (the scenes' CAN files), cam_front (the front-camera
    images, read for night brightness) and images (every camera's images, read for the
    embeddings and so the near-duplicate marks). Image paths are relative to data_root."""
    data_root = Path(data_root)
    table_dir = data_root / version
    metadata = [f"{version}/{p.name}" for p in table_dir.glob("*.json")]
    maps = [f"maps/expansion/{loc}.json" for loc in _scene_locations(table_dir, scene_names)]
    can = [f"can_bus/{s}_{m}.json" for s in scene_names for m in CAN_MESSAGES]
    return {
        "metadata": _hash_files(data_root, metadata),
        "maps": _hash_files(data_root, maps),
        "can_bus": _hash_files(data_root, can),
        "cam_front": _hash_files(data_root, cam_front),
        "images": _hash_files(data_root, images),
    }


# --- tags -------------------------------------------------------------------------------------


def _canonical(value):
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return repr(value)
        rounded = round(value, 6)
        return 0.0 if rounded == 0 else rounded  # -0.0 and 0.0 hash alike
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.generic):
        return _canonical(value.item())
    raise TypeError(f"cannot canonicalise {type(value).__name__} in a tag detail")


def _row_key(row: dict) -> tuple[str, str, str]:
    return (row["sample_token"], row["tag"], row["source"])


def _row_json(row: dict) -> str:
    canon = {
        "sample_token": row["sample_token"],
        "tag": row["tag"],
        "source": row["source"],
        "detail": _canonical(row.get("detail")),
    }
    return json.dumps(canon, sort_keys=True, separators=(",", ":"))


def tags_hash(rows: list[dict]) -> str:
    """SHA-256 of canonical JSON of (sample_token, tag, source, detail), sorted by the first three;
    detail keys sorted and floats rounded to 6 decimals."""
    canonical = [_row_json(r) for r in sorted(rows, key=_row_key)]
    return hashlib.sha256(("[" + ",".join(canonical) + "]").encode()).hexdigest()


# --- create / read ----------------------------------------------------------------------------


def _latest_version(conn: Connection) -> int | None:
    return conn.execute(select(func.max(Snapshot.version))).scalar()


def _covering_version(conn: Connection, scene_names: Iterable[str]) -> int | None:
    """Latest snapshot version if it holds every sample of every one of scene_names."""
    latest = _latest_version(conn)
    scene_names = set(scene_names)
    if latest is None or not scene_names:
        return None
    rows = conn.execute(
        select(Scene.name, Sample.token)
        .join(Sample, Sample.scene_token == Scene.token)
        .where(Scene.name.in_(scene_names))
    ).all()
    member_tokens = set(
        conn.execute(
            select(SnapshotMember.sample_token).where(SnapshotMember.version == latest)
        ).scalars()
    )
    covered = {name for name, _ in rows} == scene_names and all(
        token in member_tokens for _, token in rows
    )
    return latest if covered else None


def covering_snapshot(engine: Engine, scene_names: set[str]) -> int | None:
    """The latest snapshot's version if it already covers all samples of these scenes."""
    with engine.connect() as conn:
        return _covering_version(conn, scene_names)


def _info(row: Snapshot) -> SnapshotInfo:
    return SnapshotInfo(
        version=row.version,
        drop_name=row.drop_name,
        counts=row.counts,
        git_commit=row.git_commit,
        code_fingerprint=row.code_fingerprint,
        rules_version=row.rules_version,
        embedder=row.embedder,
        near_dup_cutoff=row.near_dup_cutoff,
        created_at=row.created_at,
    )


def _ingested_scene_names(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(
            conn.execute(
                select(Scene.name).join(Sample, Sample.scene_token == Scene.token).distinct()
            ).scalars()
        )


def create_snapshot(
    engine: Engine,
    data_root: Path,
    nuscenes_version: str,
    drop_name: str,
    cutoff: float,
    embedder_identity: str,
    repo_root: Path,
    drops_path: Path | None = None,
    near_duplicates: set[str] | None = None,
) -> SnapshotInfo | None:
    """Save snapshot N+1 = every sample ingested so far, or return None when the latest snapshot
    already covers the drop's scenes.

    near_duplicates: the marked frame tokens (from the pipeline's marking task); computed with
    `cutoff` over all member scenes when None. drops_path defaults to repo_root/drops.toml.
    """
    repo_root = Path(repo_root)
    drop = get_drop(load_drops(drops_path or repo_root / "drops.toml"), drop_name)
    if covering_snapshot(engine, set(drop.scenes)) is not None:
        return None
    marked = (
        mark_near_duplicates(engine, _ingested_scene_names(engine), cutoff)
        if near_duplicates is None
        else set(near_duplicates)
    )
    git_commit = read_git_commit(repo_root)
    fingerprint = code_fingerprint(repo_root / "src" / "scenario_miner")

    with engine.begin() as conn:
        # one snapshot writer at a time; re-check coverage under the lock
        conn.execute(text("LOCK TABLE snapshots IN EXCLUSIVE MODE"))
        if _covering_version(conn, drop.scenes) is not None:
            return None
        members = sorted(conn.execute(select(Sample.token)).scalars())
        if not members:
            raise ValueError("nothing ingested yet: a snapshot needs at least one sample")
        scenes = set(
            conn.execute(
                select(Scene.name).join(Sample, Sample.scene_token == Scene.token).distinct()
            ).scalars()
        )
        frames = conn.execute(
            select(Frame.channel, Frame.filename, Frame.embedding.is_not(None).label("embedded"))
        ).all()
        tag_rows = [
            {"sample_token": r.sample_token, "tag": r.tag, "source": r.source, "detail": r.detail}
            for r in conn.execute(
                select(Tag.sample_token, Tag.tag, Tag.source, Tag.detail).where(
                    Tag.source == "rules"
                )
            )
        ]
        cam_front = [f.filename for f in frames if f.channel == "CAM_FRONT"]
        images = [f.filename for f in frames]
        version = (_latest_version(conn) or 0) + 1
        counts = {
            "scenes": len(scenes),
            "samples": len(members),
            "frames": len(frames),
            "embedded_frames": sum(1 for f in frames if f.embedded),
            "tag_rows": len(tag_rows),
            "tags": dict(sorted(Counter(r["tag"] for r in tag_rows).items())),
            "near_duplicates": len(marked),
        }
        conn.execute(
            insert(Snapshot).values(
                version=version,
                drop_name=drop_name,
                git_commit=git_commit,
                code_fingerprint=fingerprint,
                rules_version=RULES_VERSION,
                embedder=embedder_identity,
                near_dup_cutoff=cutoff,
                input_fingerprints=input_fingerprints(
                    data_root, nuscenes_version, scenes, cam_front, images
                ),
                tags_hash=tags_hash(tag_rows),
                counts=counts,
            )
        )
        conn.execute(
            insert(SnapshotMember), [{"version": version, "sample_token": t} for t in members]
        )
        if marked:
            conn.execute(
                insert(SnapshotNearDuplicate),
                [{"version": version, "frame_token": t} for t in sorted(marked)],
            )
    return snapshot_info(engine, version)


def snapshot_info(engine: Engine, version: int) -> SnapshotInfo | None:
    with Session(engine) as session:
        row = session.get(Snapshot, version)
        return _info(row) if row is not None else None


def list_snapshots(engine: Engine) -> list[SnapshotInfo]:
    """Every snapshot, oldest first."""
    with Session(engine) as session:
        return [_info(row) for row in session.scalars(select(Snapshot).order_by(Snapshot.version))]


def latest_snapshot(engine: Engine) -> SnapshotInfo | None:
    with engine.connect() as conn:
        latest = _latest_version(conn)
    return snapshot_info(engine, latest) if latest is not None else None


def _members(session: Session, version: int) -> set[str]:
    return set(
        session.scalars(
            select(SnapshotMember.sample_token).where(SnapshotMember.version == version)
        )
    )


def _near_duplicates(session: Session, version: int) -> set[str]:
    return set(
        session.scalars(
            select(SnapshotNearDuplicate.frame_token).where(
                SnapshotNearDuplicate.version == version
            )
        )
    )


def _scenes_of(session: Session, sample_tokens: set[str]) -> set[str]:
    if not sample_tokens:
        return set()
    return set(
        session.scalars(
            select(Scene.name)
            .join(Sample, Sample.scene_token == Scene.token)
            .where(Sample.token.in_(sample_tokens))
            .distinct()
        )
    )


def _get(session: Session, version: int) -> Snapshot:
    row = session.get(Snapshot, version)
    if row is None:
        raise ValueError(f"snapshot v{version} does not exist")
    return row


def snapshot_diff(engine: Engine, version: int) -> dict:
    """Snapshot N against N-1 (or nothing for v1): new scenes and frames (counts), tag count
    deltas (tag -> +n, non-zero only), and frames newly marked as near-duplicates."""
    with Session(engine) as session:
        snap = _get(session, version)
        prev = session.get(Snapshot, version - 1)
        members = _members(session, version)
        prev_members = _members(session, version - 1) if prev else set()
        new_samples = members - prev_members
        new_frames = (
            session.scalar(
                select(func.count()).select_from(Frame).where(Frame.sample_token.in_(new_samples))
            )
            if new_samples
            else 0
        )
        tags_now = snap.counts.get("tags", {})
        tags_before = prev.counts.get("tags", {}) if prev else {}
        deltas = {
            tag: tags_now.get(tag, 0) - tags_before.get(tag, 0)
            for tag in set(tags_now) | set(tags_before)
        }
        marked = _near_duplicates(session, version) - (
            _near_duplicates(session, version - 1) if prev else set()
        )
        return {
            "new_scenes": len(_scenes_of(session, members) - _scenes_of(session, prev_members)),
            "new_frames": int(new_frames),
            "tag_deltas": dict(
                sorted(((t, d) for t, d in deltas.items() if d), key=lambda td: (-td[1], td[0]))
            ),
            "near_duplicates_marked": len(marked),
        }


def export_manifest(engine: Engine, version: int, out_dir: Path) -> Path:
    """Write snapshots' readable manifest `v<N>.json` (sample and frame tokens, no images)."""
    with Session(engine) as session:
        snap = _get(session, version)
        manifest = {
            "version": snap.version,
            "created_at": snap.created_at.isoformat(),
            "drop_name": snap.drop_name,
            "git_commit": snap.git_commit,
            "code_fingerprint": snap.code_fingerprint,
            "rules_version": snap.rules_version,
            "embedder": snap.embedder,
            "near_dup_cutoff": snap.near_dup_cutoff,
            "input_fingerprints": snap.input_fingerprints,
            "tags_hash": snap.tags_hash,
            "counts": snap.counts,
            "members": sorted(_members(session, version)),
            "near_duplicates": sorted(_near_duplicates(session, version)),
        }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"v{version}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


# --- verify -----------------------------------------------------------------------------------


def _preconditions(
    snap: Snapshot,
    data_root: Path,
    nuscenes_version: str,
    embedder: Embedder,
    repo_root: Path,
    scenes: set[str],
    cam_front: list[str],
    images: list[str],
) -> tuple[bool, list[str]]:
    v = snap.version
    lines = []
    ok = True
    commit = read_git_commit(repo_root)
    if commit == snap.git_commit:
        lines.append(f"git commit: {commit[:12]} (same as snapshot)")
    else:
        lines.append(
            f"git commit: snapshot {snap.git_commit[:12]}, now {commit[:12]} "
            "(informational, not a failure)"
        )
    fingerprint = code_fingerprint(Path(repo_root) / "src" / "scenario_miner")
    if fingerprint == snap.code_fingerprint:
        lines.append(f"code fingerprint: {fingerprint[:12]} matches")
    else:
        ok = False
        lines.append(
            f"code changed since v{v} — cannot claim a rebuild "
            f"(fingerprint {snap.code_fingerprint[:12]} -> {fingerprint[:12]})"
        )
    if RULES_VERSION == snap.rules_version:
        lines.append(f"rules version: {RULES_VERSION} matches")
    else:
        ok = False
        lines.append(
            f"rules version changed since v{v}: {snap.rules_version} -> {RULES_VERSION}"
            " — cannot claim a rebuild"
        )
    if embedder.identity == snap.embedder:
        lines.append(f"embedder: {embedder.identity} matches")
    else:
        ok = False
        lines.append(f"embedder differs: snapshot {snap.embedder}, given {embedder.identity}")
    now = input_fingerprints(data_root, nuscenes_version, scenes, cam_front, images)
    changed = [g for g in INPUT_GROUPS if now.get(g) != snap.input_fingerprints.get(g)]
    if changed:
        ok = False
        lines.append(f"inputs changed: {', '.join(changed)}")
    else:
        lines.append(f"inputs unchanged: {', '.join(INPUT_GROUPS)}")
    return ok, lines


def _check_tags(
    engine: Engine,
    session: Session,
    snap: Snapshot,
    data_root: Path,
    scenes: set[str],
    members: set[str],
) -> tuple[bool, str]:
    contexts = [c for c in build_contexts(engine, data_root, scenes) if c.sample_token in members]
    rebuilt = compute_tag_rows(contexts)
    if tags_hash(rebuilt) == snap.tags_hash:
        return True, f"tags rebuilt: {len(rebuilt)}/{len(rebuilt)} identical"
    # The snapshot stores only a hash; count row differences against the stored tags.
    stored = {
        _row_key(r._asdict()): _row_json(r._asdict())
        for r in session.execute(
            select(Tag.sample_token, Tag.tag, Tag.source, Tag.detail).where(
                Tag.source == "rules", Tag.sample_token.in_(members)
            )
        )
    }
    fresh = {_row_key(r): _row_json(r) for r in rebuilt}
    keys = set(stored) | set(fresh)
    same = sum(1 for k in keys if stored.get(k) == fresh.get(k))
    return False, f"tags rebuilt: {same}/{len(keys)} identical - MISMATCH with v{snap.version}"


def _check_embeddings(
    session: Session, data_root: Path, embedder: Embedder, members: set[str], n: int, seed: int
) -> tuple[bool, list[str]]:
    frames = session.execute(
        select(Frame.token, Frame.filename, Frame.embedding)
        .where(Frame.embedding.is_not(None), Frame.sample_token.in_(members))
        .order_by(Frame.token)
    ).all()
    chosen = random.Random(seed).sample(frames, min(n, len(frames)))
    # straight to the model: the embedding cache is deliberately not consulted
    paths = [Path(data_root) / filename for _, filename, _ in chosen]
    try:
        fresh = list(embedder.embed_images(paths)) if paths else []
    except OSError:  # an unreadable image: embed one by one so the others are still checked
        fresh = []
        for path in paths:
            try:
                fresh.append(embedder.embed_images([path])[0])
            except OSError:
                fresh.append(None)
    cosines: list[float] = []
    for (_, _, stored), vec in zip(chosen, fresh, strict=True):
        if vec is None:
            cosines.append(float("nan"))
            continue
        stored = np.asarray(stored, dtype=float)
        denom = float(np.linalg.norm(stored) * np.linalg.norm(vec))
        cosines.append(float(stored @ vec) / denom if denom else 0.0)
    within = sum(1 for c in cosines if c >= EMBEDDING_TOLERANCE)
    lines = [
        f"embeddings checked: {within}/{len(chosen)} within tolerance "
        f"(cosine >= {EMBEDDING_TOLERANCE})"
    ]
    if within < len(chosen):
        bad = [
            f"{token} ({c:.4f})"
            for (token, _, _), c in zip(chosen, cosines, strict=True)
            if not c >= EMBEDDING_TOLERANCE
        ]
        lines.append(f"embeddings outside tolerance: {', '.join(bad)}")
    return within == len(chosen), lines


def verify_snapshot(
    engine: Engine,
    data_root: Path,
    nuscenes_version: str,
    version: int,
    embedder: Embedder,
    repo_root: Path,
    sample_frames: int = 20,
    seed: int = 7,
) -> VerifyResult:
    """Rebuild snapshot `version`'s results from its inputs and compare.

    Preconditions (code fingerprint, rules version, embedder, input fingerprints) must match;
    a different git commit alone is reported, not a failure. Then: rebuild tags in memory and
    compare the hash, re-embed a seeded sample of frames without the cache (cosine >= 0.999),
    and re-mark near-duplicates with the snapshot's stored cut-off.
    """
    with Session(engine) as session:
        snap = session.get(Snapshot, version)
        if snap is None:
            return VerifyResult(False, [f"snapshot v{version} does not exist"])
        members = _members(session, version)
        scenes = _scenes_of(session, members)
        frames = session.execute(
            select(Frame.channel, Frame.filename).where(Frame.sample_token.in_(members))
        ).all()
        cam_front = [f.filename for f in frames if f.channel == "CAM_FRONT"]
        images = [f.filename for f in frames]
        lines = [f"verifying snapshot v{version} (drop {snap.drop_name})"]
        ok, pre = _preconditions(
            snap,
            Path(data_root),
            nuscenes_version,
            embedder,
            repo_root,
            scenes,
            cam_front,
            images,
        )
        lines += pre
        if not ok:
            lines.append(f"verify v{version}: FAILED (preconditions not met, nothing rebuilt)")
            return VerifyResult(False, lines)

        tags_ok, tag_line = _check_tags(engine, session, snap, Path(data_root), scenes, members)
        lines.append(tag_line)
        emb_ok, emb_lines = _check_embeddings(
            session, data_root, embedder, members, sample_frames, seed
        )
        lines += emb_lines
        cutoff = snap.near_dup_cutoff
        stored = _near_duplicates(session, version)
    remarked = mark_near_duplicates(engine, scenes, cutoff)
    nd_ok = remarked == stored
    nd_line = (
        f"near-duplicates re-marked: {len(remarked & stored)}/{len(remarked | stored)} "
        f"identical (cut-off {cutoff:g})"
    )
    lines.append(nd_line if nd_ok else f"{nd_line} - MISMATCH with v{version}")
    ok = tags_ok and emb_ok and nd_ok
    lines.append(f"verify v{version}: {'OK' if ok else 'FAILED'}")
    return VerifyResult(ok, lines)
