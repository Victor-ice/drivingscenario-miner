import numpy as np
import pytest

from scenario_miner.selection import (
    PoolFrame,
    curated_subset,
    near_duplicate_tokens,
    paired_subsets,
    random_subset,
    scene_folds,
)

CUTOFF = 0.99


def _rand_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=512)
    return v / np.linalg.norm(v)


def _pool(spec: dict[str, list], seed: int = 123) -> list[PoolFrame]:
    """spec: label -> list of (count, tags) groups; random vectors, 4 scenes."""
    rng = np.random.default_rng(seed)
    frames: list[PoolFrame] = []
    i = 0
    for label, groups in spec.items():
        for count, tags in groups:
            for _ in range(count):
                frames.append(
                    PoolFrame(f"t{i}", f"scene-{i % 4}", i, label, frozenset(tags), _rand_vec(rng))
                )
                i += 1
    return frames


def _tokens(frames):
    return [f.token for f in frames]


def test_scene_folds_sorted_pairs():
    names = [f"scene-{i:04d}" for i in range(10)]
    shuffled = list(np.random.default_rng(0).permutation(names))
    folds = scene_folds(shuffled, 5)
    assert folds == [[names[2 * i], names[2 * i + 1]] for i in range(5)]
    flat = [s for f in folds for s in f]
    assert len(flat) == len(set(flat)) == 10


def test_scene_folds_not_divisible():
    with pytest.raises(ValueError):
        scene_folds([f"s{i}" for i in range(10)], 3)


def test_near_duplicates_compare_with_last_kept():
    theta = np.arccos(0.995)  # each step: cos 0.995 to the previous frame
    frames = []
    for k in range(7):
        v = np.zeros(512)
        v[0], v[1] = np.cos(k * theta), np.sin(k * theta)
        frames.append(PoolFrame(f"f{k}", "s", k, "keep_going", frozenset(), v))
    marked = near_duplicate_tokens(frames[::-1], CUTOFF)  # input order must not matter
    # kept: 0, 2, 4, 6 (frame 2 is 0.980 from frame 0); marked: 1, 3, 5
    assert marked == {"f1", "f3", "f5"}


def test_near_duplicates_per_scene():
    v = np.zeros(512)
    v[0] = 1.0
    a = PoolFrame("a", "s1", 1, "x", frozenset(), v)
    b = PoolFrame("b", "s2", 2, "x", frozenset(), v)
    assert near_duplicate_tokens([a, b], CUTOFF) == set()


def test_curated_balances_classes():
    pool = _pool(
        {
            "keep_going": [(450, ())],
            "slow_down": [(12, ())],
            "stop": [(12, ())],
            "turn_left": [(12, ())],
            "turn_right": [(12, ())],
        }
    )
    out = curated_subset(pool, 50, np.random.default_rng(0), CUTOFF)
    counts = {c: sum(f.label == c for f in out) for c in {f.label for f in pool}}
    assert len(out) == 50
    assert set(counts.values()) == {10}


def test_curated_small_class_takes_all_and_remainder_filled_uniformly():
    pool = _pool(
        {
            "keep_going": [(200, ())],
            "slow_down": [(5, ())],
            "stop": [(60, ())],
            "turn": [(60, ())],
        }
    )
    for seed in range(10):
        out = curated_subset(pool, 40, np.random.default_rng(seed), CUTOFF)
        toks = _tokens(out)
        assert len(out) == 40 and len(set(toks)) == 40
        assert sum(f.label == "slow_down" for f in out) == 5  # all of them
        # share is 10; the 5 unused slots are filled from the other frames
        assert sum(f.label != "slow_down" for f in out) == 35
        for c in ("keep_going", "stop", "turn"):
            assert sum(f.label == c for f in out) >= 10


def test_curated_prefers_rare_tags():
    pool = _pool({"keep_going": [(10, {"night"}), (90, ())]})
    rare = other = 0
    for seed in range(200):
        out = curated_subset(pool, 20, np.random.default_rng(seed), CUTOFF)
        rare += sum("night" in f.tags for f in out)
        other += sum("night" not in f.tags for f in out)
    rare_rate = rare / (200 * 10)
    other_rate = other / (200 * 90)
    assert rare_rate > 3 * other_rate


def test_curated_takes_all_when_pool_small():
    pool = _pool({"keep_going": [(20, ())], "stop": [(10, ())]})
    out = curated_subset(pool, 50, np.random.default_rng(0), CUTOFF)
    assert len(out) == 30
    rnd, cur = paired_subsets(pool, 50, 0, CUTOFF)
    assert len(cur) == 30 and len(rnd) == 30


def test_paired_random_size_matches_curated_after_dedup():
    base = _pool({"keep_going": [(10, ())]})
    vec = base[0].vector
    dup = [PoolFrame(f"d{i}", "dupscene", i, "keep_going", frozenset(), vec) for i in range(40)]
    pool = base + dup  # 40 duplicates collapse to 1 -> 11 usable
    rnd, cur = paired_subsets(pool, 30, 1, CUTOFF)
    assert len(cur) == 11 and len(rnd) == 11


def test_paired_subsets_deterministic_by_seed():
    pool = _pool({"keep_going": [(200, ())], "stop": [(100, {"night"})], "turn": [(50, ())]})
    r1, c1 = paired_subsets(pool, 60, 7, CUTOFF)
    r2, c2 = paired_subsets(pool, 60, 7, CUTOFF)
    assert _tokens(r1) == _tokens(r2) and _tokens(c1) == _tokens(c2)
    r3, c3 = paired_subsets(pool, 60, 8, CUTOFF)
    assert _tokens(r1) != _tokens(r3) and _tokens(c1) != _tokens(c3)


def test_random_subset_basic():
    pool = _pool({"keep_going": [(50, ())]})
    out = random_subset(pool, 20, np.random.default_rng(0))
    assert len(out) == 20 and len(set(_tokens(out))) == 20
    assert len(random_subset(pool, 500, np.random.default_rng(0))) == 50


def _dup_pool():
    rng = np.random.default_rng(5)
    frames = []
    for s in range(3):
        v = _rand_vec(rng)
        for k in range(20):  # identical vectors -> near-duplicates of the scene's first frame
            frames.append(PoolFrame(f"s{s}f{k}", f"sc{s}", k, "keep_going", frozenset(), v))
    return frames


def test_curated_has_no_near_duplicates():
    pool = _dup_pool()
    out = curated_subset(pool, 50, np.random.default_rng(0), CUTOFF)
    assert len(out) == 3
    assert near_duplicate_tokens(out, CUTOFF) == set()


def test_ablation_dedup_off_keeps_near_duplicates():
    pool = _dup_pool()
    out = curated_subset(pool, 50, np.random.default_rng(0), CUTOFF, dedup=False)
    assert len(out) == 50
    assert near_duplicate_tokens(out, CUTOFF) != set()


def test_ablation_balance_off_follows_pool_mix():
    pool = _pool(
        {
            "keep_going": [(450, ())],
            "slow_down": [(12, ())],
            "stop": [(12, ())],
            "turn_left": [(12, ())],
            "turn_right": [(12, ())],
        }
    )
    kg = []
    for seed in range(20):
        out = curated_subset(pool, 50, np.random.default_rng(seed), CUTOFF, balance=False)
        assert len(out) == 50
        kg.append(sum(f.label == "keep_going" for f in out))
    assert np.mean(kg) > 35  # pool mix is 90% (expect ~45); balanced would give exactly 10


def test_ablation_rare_off_picks_rare_at_base_rate():
    pool = _pool({"keep_going": [(10, {"night"}), (90, ())]})
    n_night = 0
    n_night_rare_on = 0
    for seed in range(200):
        out = curated_subset(pool, 20, np.random.default_rng(seed), CUTOFF, rare=False)
        n_night += sum("night" in f.tags for f in out)
        out_on = curated_subset(pool, 20, np.random.default_rng(seed), CUTOFF)
        n_night_rare_on += sum("night" in f.tags for f in out_on)
    assert 0.07 < n_night / (200 * 20) < 0.13  # base rate 10%
    assert n_night_rare_on / (200 * 20) > 0.3
