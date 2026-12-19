import dataclasses
import warnings

import numpy as np
import pytest
from sqlalchemy import text

from scenario_miner.experiment import (
    ABLATION_METHODS,
    BOOTSTRAP_RESAMPLES,
    FINAL_SEED,
    NO_DIFFERENCE,
    PER_TAG_FLOOR,
    TIE_REASON,
    FitResult,
    NullLogger,
    balanced_accuracy,
    bootstrap_ci,
    choose_final_method,
    dataset_fingerprint,
    fit_and_score,
    interpret,
    load_pool,
    run_ablation,
    run_comparison,
    run_sensitivity,
    same_conclusion,
    train_final_model,
)
from scenario_miner.labels import LABEL_VERSION
from scenario_miner.selection import PoolFrame, paired_subsets

CUTOFF = 0.99
CLASSES = ("keep_going", "slow_down", "stop", "turn")
SCENES = [f"scene-{i:04d}" for i in range(10)]
DIM = 16
SPEED = {"keep_going": 10.0, "slow_down": 6.0, "stop": 0.3, "turn": 4.0}
YAW = {"keep_going": 0.0, "slow_down": 0.0, "stop": 0.0, "turn": 0.2}
SMALL = {"n_folds": 5, "budget": 40, "seeds": range(3), "cutoff": CUTOFF}


def _pool(per_class_per_scene: int = 5, seed: int = 0, noise: float = 0.6):
    """Ten scenes, four separable classes in every scene (picture clusters + speed/yaw).

    Tags: 'common' on 3 of every 5 frames, 'rare' on exactly PER_TAG_FLOOR - 1 frames and
    'edge' on exactly PER_TAG_FLOOR frames.
    """
    rng = np.random.default_rng(seed)
    centers = {c: rng.normal(size=DIM) for c in CLASSES}
    centers = {c: v / np.linalg.norm(v) for c, v in centers.items()}
    frames: list[PoolFrame] = []
    state: dict[str, tuple[float, float]] = {}
    i = 0
    for scene in SCENES:
        for c in CLASSES:
            for k in range(per_class_per_scene):
                tags = set()
                if k % 5 in (0, 2, 4):
                    tags.add("common")
                if i < PER_TAG_FLOOR - 1:
                    tags.add("rare")
                if 100 <= i < 100 + PER_TAG_FLOOR:
                    tags.add("edge")
                vec = centers[c] + noise * rng.normal(size=DIM) / np.sqrt(DIM)
                token = f"{scene}-{c}-{k}"
                frames.append(PoolFrame(token, scene, i, c, frozenset(tags), vec))
                state[token] = (
                    SPEED[c] + float(rng.normal(scale=0.5)),
                    YAW[c] + float(rng.normal(scale=0.03)),
                )
                i += 1
    return frames, state


class RecordingLogger:
    def __init__(self):
        self.fits: list[FitResult] = []

    def start(self, params: dict, tags: dict) -> None:
        pass

    def log_fit(self, result: FitResult) -> None:
        self.fits.append(result)

    def finish(self, summary: dict) -> None:
        pass


@pytest.fixture(scope="module")
def pool():
    return _pool()


@pytest.fixture(scope="module")
def primary(pool):
    frames, state = pool
    return run_comparison(frames, state, **SMALL, logger=NullLogger())


# --- scoring -----------------------------------------------------------------------------------


def test_balanced_accuracy_counts_only_classes_in_y_true():
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "c", "b", "b"]  # 'c' is predicted but absent from y_true
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert balanced_accuracy(y_true, y_pred) == pytest.approx((0.5 + 1.0) / 2)


def test_balanced_accuracy_beats_chance_on_separable_pool(pool):
    frames, state = pool
    train = [f for f in frames if f.scene not in SCENES[:2]]
    test = [f for f in frames if f.scene in SCENES[:2]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        score, model = fit_and_score(train, test, state)
    assert score.skipped is None and model is not None
    assert score.n_train == len(train)
    assert score.balanced_accuracy > 0.9  # chance is 0.25 with four classes
    assert 0.0 < score.macro_f1 <= 1.0
    assert score.y_true == [f.label for f in test]
    assert len(score.y_pred) == len(test)
    assert score.test_tags == [f.tags for f in test]


def test_state_standardised_on_train_only(pool):
    frames, state = pool
    train = [f for f in frames if f.scene not in SCENES[:2]]
    test = [f for f in frames if f.scene in SCENES[:2]]
    base, model = fit_and_score(train, test, state, use_picture=False)
    shifted_state = dict(state)
    for f in test:
        speed, yaw = state[f.token]
        shifted_state[f.token] = (speed + 100.0, yaw)
    shifted, _ = fit_and_score(train, test, shifted_state, use_picture=False)
    assert base.balanced_accuracy > 0.8
    assert shifted.balanced_accuracy < base.balanced_accuracy - 0.3
    # the scaler's statistics are those of the training subset
    scaler = model.named_steps["features"].named_transformers_["state"]
    train_state = np.array([state[f.token] for f in train])
    np.testing.assert_allclose(scaler.mean_, train_state.mean(axis=0))
    np.testing.assert_allclose(scaler.scale_, train_state.std(axis=0))


def test_one_class_training_subset_is_skipped_not_crash(pool):
    frames, state = pool
    stops = [f for f in frames if f.label == "stop"]
    score, model = fit_and_score(stops, frames[:10], state)
    assert model is None
    assert score.skipped == "one class in training subset"
    assert score.balanced_accuracy is None and score.macro_f1 is None
    assert score.y_pred == []

    # whole comparison: scene-a is all 'stop', so the fold that trains on it is skipped
    two = [
        dataclasses.replace(f, scene="scene-a", label="stop")
        if f.scene in SCENES[:5]
        else dataclasses.replace(f, scene="scene-b")
        for f in frames
    ]
    result = run_comparison(
        two, state, n_folds=2, budget=40, seeds=range(2), cutoff=CUTOFF, logger=NullLogger()
    )
    skipped = [r for r in result.fits if r.skipped]
    assert len(skipped) == 2 * 3  # 2 seeds x (random, curated, state_only) on fold 1
    assert {r.fold for r in skipped} == {1}
    assert all(r.skipped == "one class in training subset" for r in skipped)
    assert all(r.balanced_accuracy is None for r in skipped)
    assert result.skipped == 6
    assert (result.n_pairs, result.dropped_pairs) == (2, 2)
    assert result.diff_ci is not None

    # nothing left to compare: no interval, reported as no measurable difference
    split = [dataclasses.replace(f, label="keep_going") if f.scene == "scene-b" else f for f in two]
    none = run_comparison(
        split, state, n_folds=2, budget=40, seeds=range(2), cutoff=CUTOFF, logger=NullLogger()
    )
    assert none.skipped == 2 * 2 * 3
    assert none.diff_mean is None and none.diff_ci is None
    assert none.stats["curated"].mean is None
    assert interpret(none) == NO_DIFFERENCE
    assert choose_final_method(none) == ("curated", TIE_REASON)


# --- the comparison ----------------------------------------------------------------------------


def test_comparison_is_deterministic(pool, primary):
    frames, state = pool
    logger = RecordingLogger()
    again = run_comparison(frames, state, **SMALL, logger=logger)
    assert again == primary
    assert again.fits == logger.fits
    assert len(logger.fits) == 3 * 5 * 3  # seeds x folds x (random, curated, state_only)
    assert {r.method for r in logger.fits} == {"random", "curated", "state_only"}
    assert all(r.C == 1.0 for r in logger.fits)
    assert set(primary.stats) == {"random", "curated", "state_only"}
    assert primary.state_only == primary.stats["state_only"]
    for stats in primary.stats.values():
        assert stats.n == 15 and stats.mean > 0.5 and stats.sd is not None
    # random is the same size as curated and the state-only baseline uses the random subset
    for seed in range(3):
        for fold in range(5):
            by = {r.method: r for r in primary.fits if (r.seed, r.fold) == (seed, fold)}
            assert by["random"].n_train == by["curated"].n_train == by["state_only"].n_train
    assert primary.skipped == 0 and primary.n_pairs == 15 and primary.dropped_pairs == 0
    diffs = [
        c.balanced_accuracy - r.balanced_accuracy
        for c, r in zip(
            [f for f in primary.fits if f.method == "curated"],
            [f for f in primary.fits if f.method == "random"],
            strict=True,
        )
    ]
    assert primary.diff_mean == pytest.approx(np.mean(diffs))
    assert primary.diff_ci == bootstrap_ci(diffs)


def test_bootstrap_ci_resamples_with_seed_0():
    diffs = [0.1, -0.05, 0.02, 0.07, 0.0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diffs), size=(BOOTSTRAP_RESAMPLES, len(diffs)))
    means = np.asarray(diffs)[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    assert bootstrap_ci(diffs) == (pytest.approx(lo), pytest.approx(hi))
    assert bootstrap_ci([0.03] * 4) == (pytest.approx(0.03), pytest.approx(0.03))
    assert bootstrap_ci([]) is None


def test_interpret_and_final_method(primary):
    def with_ci(lo, hi):
        return dataclasses.replace(primary, diff_ci=(lo, hi), diff_mean=(lo + hi) / 2)

    tie = with_ci(-0.01, 0.02)
    assert interpret(tie) == "no measurable difference at this data size"
    assert choose_final_method(tie) == (
        "curated",
        "no measurable difference; curated is smaller-redundancy by construction",
    )
    better = with_ci(0.01, 0.03)
    assert interpret(better) == "curated better"
    assert choose_final_method(better)[0] == "curated"
    worse = with_ci(-0.03, -0.01)
    assert interpret(worse) == "random better"
    method, reason = choose_final_method(worse)
    assert method == "random" and reason != TIE_REASON


def test_choose_final_method_needs_the_primary_comparison(primary):
    sensitivity = dataclasses.replace(primary, C=10.0)
    with pytest.raises(ValueError, match="primary"):
        choose_final_method(sensitivity)
    no_baseline = dataclasses.replace(
        primary, stats={k: v for k, v in primary.stats.items() if k != "state_only"}
    )
    with pytest.raises(ValueError, match="primary"):
        choose_final_method(no_baseline)


def test_per_tag_floor_lists_small_tags(primary):
    assert primary.below_floor == ["rare"]  # 29 tagged frames
    for method in ("random", "curated", "state_only"):
        assert set(primary.per_tag[method]) == {"common", "edge"}  # 'edge' has exactly 30
        assert all(0.0 <= v <= 1.0 for v in primary.per_tag[method].values())
    # pooled over every (seed, fold) run of the method, restricted to frames carrying the tag
    y_true, y_pred = [], []
    for r in primary.fits:
        if r.method == "curated":
            for t, p, tags in zip(r.y_true, r.y_pred, r.test_tags, strict=True):
                if "common" in tags:
                    y_true.append(t)
                    y_pred.append(p)
    assert len(y_true) == 3 * 120  # three seeds x 120 'common' frames (each tested once a seed)
    assert primary.per_tag["curated"]["common"] == pytest.approx(balanced_accuracy(y_true, y_pred))


# --- secondary analyses -----------------------------------------------------------------------


def test_ablation_and_sensitivity_deterministic_and_labelled(pool, primary):
    frames, state = pool
    logger = RecordingLogger()
    ablation = run_ablation(frames, state, **SMALL, logger=logger, primary=primary)
    assert ablation == run_ablation(frames, state, **SMALL, logger=NullLogger(), primary=primary)
    assert ABLATION_METHODS == ("curated_no_dedup", "curated_no_balance", "curated_no_rare")
    assert len(logger.fits) == 3 * 5 * 3
    assert {r.method for r in logger.fits} == set(ABLATION_METHODS)
    assert all(r.C == 1.0 for r in logger.fits)
    assert set(ablation.stats) == set(ablation.diffs) == set(ABLATION_METHODS)
    curated = {(r.seed, r.fold): r.balanced_accuracy for r in primary.fits if r.method == "curated"}
    for method in ABLATION_METHODS:
        mine = [r for r in ablation.fits if r.method == method]
        diffs = [r.balanced_accuracy - curated[(r.seed, r.fold)] for r in mine]
        assert ablation.diffs[method].mean == pytest.approx(np.mean(diffs))
        assert ablation.diffs[method].ci == bootstrap_ci(diffs)
        assert ablation.diffs[method].n_pairs == 15
    # without de-duplication the subset is drawn from the whole pool, so it fills the budget
    assert all(r.n_train == 40 for r in ablation.fits if r.method == "curated_no_dedup")
    with pytest.raises(ValueError):
        run_ablation(frames, state, **{**SMALL, "budget": 30}, logger=NullLogger(), primary=primary)

    logger = RecordingLogger()
    sens = run_sensitivity(frames, state, **SMALL, logger=logger)
    assert sens == run_sensitivity(frames, state, **SMALL, logger=NullLogger())
    assert set(sens) == {0.1, 10.0}
    assert len(logger.fits) == 2 * 3 * 5 * 2  # Cs x seeds x folds x (random, curated)
    assert {r.C for r in logger.fits} == {0.1, 10.0}
    assert {r.method for r in logger.fits} == {"random", "curated"}
    for c, result in sens.items():
        assert result.C == c and result.state_only is None
        # same subsets as the primary comparison: only C changed
        for r in result.fits:
            twin = next(
                p for p in primary.fits if (p.method, p.seed, p.fold) == (r.method, r.seed, r.fold)
            )
            assert r.n_train == twin.n_train and r.y_true == twin.y_true

    tie = dataclasses.replace(primary, diff_ci=(-0.01, 0.02))
    win = dataclasses.replace(primary, diff_ci=(0.01, 0.02))
    assert same_conclusion(tie, {0.1: tie, 10.0: tie})
    assert not same_conclusion(tie, {0.1: tie, 10.0: win})


# --- final model and fingerprint ----------------------------------------------------------------


def test_train_final_model_on_all_scenes(pool):
    frames, state = pool
    model, subset = train_final_model(frames, state, "curated", budget=40, cutoff=CUTOFF, seed=0)
    again, subset_again = train_final_model(frames, state, "curated", budget=40, cutoff=CUTOFF)
    x = np.array([[*f.vector, *state[f.token]] for f in frames[:20]])
    np.testing.assert_array_equal(model.predict_proba(x), again.predict_proba(x))
    assert set(model.classes_) == set(CLASSES)
    assert model.named_steps["model"].C == 1.0
    assert FINAL_SEED == 0  # the default seed is the one the flow logs
    assert subset == subset_again and 0 < len(subset) <= 40
    # the returned frames are exactly the method's subset in the comparison's selection
    random, curated = paired_subsets(frames, 40, FINAL_SEED, CUTOFF)
    assert subset == curated
    _, random_subset = train_final_model(frames, state, "random", budget=40, cutoff=CUTOFF)
    assert random_subset == random
    with pytest.raises(ValueError):
        train_final_model(frames, state, "state_only", budget=40, cutoff=CUTOFF)


def test_dataset_fingerprint_depends_on_tokens_only(pool):
    frames, _ = pool
    fp = dataset_fingerprint(frames)
    assert len(fp) == 64
    assert dataset_fingerprint(list(reversed(frames))) == fp
    assert dataset_fingerprint(frames[:-1]) != fp


# --- the database ---------------------------------------------------------------------------


def test_load_pool_inherits_tags_and_skips_unlabelled(engine, tmp_path):
    from scenario_miner.embedder import HashEmbedder
    from scenario_miner.ingest import ingest
    from scenario_miner.labels import label_training_frames
    from scenario_miner.nuscenes import load_tables
    from scenario_miner.training_frames import (
        embed_training_frames,
        load_front_frame_rows,
        sync_training_frames,
    )
    from tests.fixtures import SCENE_NAMES, add_front_sweeps, add_maps_and_can, make_dataset

    root = make_dataset(tmp_path)
    add_maps_and_can(root)
    add_front_sweeps(root, per_scene=8)
    ingest(engine, load_tables(root, "v1.0-mini"))
    rows = load_front_frame_rows(root, "v1.0-mini", set(SCENE_NAMES))
    sync_training_frames(engine, rows)
    embed_training_frames(engine, HashEmbedder(), root)
    label_training_frames(engine, root / "can_bus")

    with engine.begin() as conn:
        labelled = [
            r.token
            for r in conn.execute(
                text("SELECT token FROM training_frames WHERE label IS NOT NULL ORDER BY token")
            )
        ]
        no_label, no_vector, right_turn = labelled[0], labelled[1], labelled[2]
        conn.execute(
            text("UPDATE training_frames SET label = NULL, label_version = NULL WHERE token = :t"),
            {"t": no_label},
        )
        conn.execute(
            text("UPDATE training_frames SET embedding = NULL WHERE token = :t"), {"t": no_vector}
        )
        conn.execute(
            text("UPDATE training_frames SET label = 'turn_right' WHERE token = :t"),
            {"t": right_turn},
        )
        anchor = conn.execute(
            text("SELECT nearest_sample_token FROM training_frames WHERE token = :t"),
            {"t": right_turn},
        ).scalar_one()
        for tag, source in (("night", "rules"), ("cyclist", "rules"), ("rain", "vlm")):
            conn.execute(
                text(
                    "INSERT INTO tags (sample_token, tag, source, version) "
                    "VALUES (:s, :tag, :src, 'v')"
                ),
                {"s": anchor, "tag": tag, "src": source},
            )
        expected = {
            r.token: (r.speed_mps, r.yaw_rate, r.nearest_sample_token)
            for r in conn.execute(
                text(
                    "SELECT token, speed_mps, yaw_rate, nearest_sample_token FROM training_frames "
                    "WHERE label IS NOT NULL AND embedding IS NOT NULL"
                )
            )
        }

    frames, state = load_pool(engine, set(SCENE_NAMES))
    tokens = [f.token for f in frames]
    assert no_label not in tokens and no_vector not in tokens
    assert set(tokens) == set(expected) and len(tokens) == len(set(tokens))
    assert frames == sorted(frames, key=lambda f: (f.scene, f.timestamp, f.token))
    by_token = {f.token: f for f in frames}
    assert by_token[right_turn].label == "turn"
    assert {f.label for f in frames} <= set(CLASSES)
    for f in frames:
        anchor_of = expected[f.token][2]
        assert f.tags == (frozenset({"night", "cyclist"}) if anchor_of == anchor else frozenset())
        assert f.vector.shape == (512,)
        assert state[f.token] == pytest.approx(expected[f.token][:2])
    assert set(state) == set(tokens)
    # only one scene asked for
    one, _ = load_pool(engine, {SCENE_NAMES[1]})
    assert {f.scene for f in one} == {SCENE_NAMES[1]}
    assert dataset_fingerprint(frames) != dataset_fingerprint(one)
    assert LABEL_VERSION == "next-move-v1"
