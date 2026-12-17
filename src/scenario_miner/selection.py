"""Scene folds and training-subset selection (random vs curated) for the week 4 experiment.

Pure Python + numpy: callers build PoolFrames (labels already mapped to training classes) and
this module picks which frames to train on. All randomness comes from the rng passed in.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

NO_TAG = "none"


@dataclass(frozen=True, eq=False)
class PoolFrame:
    token: str
    scene: str
    timestamp: int
    label: str
    tags: frozenset[str]
    vector: np.ndarray


def scene_folds(scene_names: Iterable[str], n_folds: int) -> list[list[str]]:
    """Sorted names split into n_folds consecutive chunks of equal size."""
    names = sorted(scene_names)
    if n_folds <= 0 or len(names) % n_folds:
        raise ValueError(f"{len(names)} scenes cannot be split into {n_folds} equal folds")
    size = len(names) // n_folds
    return [names[i * size : (i + 1) * size] for i in range(n_folds)]


def near_duplicate_tokens(pool: list[PoolFrame], cutoff: float) -> set[str]:
    """Tokens marked as near-duplicates: per scene in timestamp order, the first frame is kept and
    a later frame is marked when its cosine with the last KEPT frame is >= cutoff."""
    by_scene: dict[str, list[PoolFrame]] = {}
    for f in pool:
        by_scene.setdefault(f.scene, []).append(f)
    marked: set[str] = set()
    for frames in by_scene.values():
        frames.sort(key=lambda f: (f.timestamp, f.token))
        kept = _unit(frames[0].vector)
        for f in frames[1:]:
            vec = _unit(f.vector)
            if float(kept @ vec) >= cutoff:
                marked.add(f.token)
            else:
                kept = vec
    return marked


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n else v


def random_subset(pool: list[PoolFrame], size: int, rng: np.random.Generator) -> list[PoolFrame]:
    """Uniform sample without replacement (all frames when the pool is smaller than size)."""
    size = min(size, len(pool))
    idx = np.sort(rng.choice(len(pool), size=size, replace=False))
    return [pool[i] for i in idx]


def _rare_weights(pool: list[PoolFrame]) -> np.ndarray:
    """1 / frequency of each frame's rarest tag; untagged frames carry the tag 'none'."""
    freq = Counter(t for f in pool for t in (f.tags or {NO_TAG}))
    return np.array([1.0 / min(freq[t] for t in (f.tags or {NO_TAG})) for f in pool])


def _draw(
    candidates: list[int], k: int, weights: np.ndarray | None, rng: np.random.Generator
) -> list[int]:
    """k indices from candidates without replacement; weighted when weights is given."""
    k = min(k, len(candidates))
    if k <= 0:
        return []
    p = None
    if weights is not None:
        w = weights[candidates]
        p = w / w.sum()
    picked = rng.choice(len(candidates), size=k, replace=False, p=p)
    return [candidates[i] for i in picked]


def curated_subset(
    pool: list[PoolFrame],
    budget: int,
    rng: np.random.Generator,
    cutoff: float,
    *,
    dedup: bool = True,
    balance: bool = True,
    rare: bool = True,
) -> list[PoolFrame]:
    """Curated training subset: de-duplicate, balance classes, prefer rare tags.

    The flags switch a step off for the ablation: dedup=False skips near-duplicate removal,
    balance=False samples over the whole pool, rare=False samples uniformly (not by tag weight).
    """
    if dedup:
        drop = near_duplicate_tokens(pool, cutoff)
        pool = [f for f in pool if f.token not in drop]
    target = min(budget, len(pool))
    if target <= 0:
        return []
    weights = _rare_weights(pool) if rare else None
    if not balance:
        chosen = _draw(list(range(len(pool))), target, weights, rng)
    else:
        by_class: dict[str, list[int]] = {}
        for i, f in enumerate(pool):
            by_class.setdefault(f.label, []).append(i)
        share = budget // len(by_class)
        chosen = []
        for label in sorted(by_class):
            chosen += _draw(by_class[label], share, weights, rng)  # fewer than share: takes all
        taken = set(chosen)
        rest = [i for i in range(len(pool)) if i not in taken]
        chosen += _draw(rest, target - len(chosen), None, rng)
    return [pool[i] for i in sorted(chosen)]


def paired_subsets(
    pool: list[PoolFrame], budget: int, seed: int, cutoff: float
) -> tuple[list[PoolFrame], list[PoolFrame]]:
    """(random, curated) for one seed; random has the same size as curated's actual size."""
    random_rng, curated_rng = np.random.default_rng(seed).spawn(2)
    curated = curated_subset(pool, budget, curated_rng, cutoff)
    return random_subset(pool, len(curated), random_rng), curated
