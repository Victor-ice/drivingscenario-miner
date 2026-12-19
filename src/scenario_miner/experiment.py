"""The pre-registered week 4 experiment: curated vs random training subsets.

Model: multinomial logistic regression on the CLIP vector of the front picture plus the car's
current speed and yaw rate (the two state numbers standardised on the training subset only).
Metric: balanced accuracy (mean recall over the classes present in the test fold); macro-F1 is
recorded too. Every value below is fixed by the design (docs/superpowers/specs/
2026-12-17-week4-design.md, "Experiment design") before any result exists; none is tuned.

Primary: random vs curated (same seed and fold, random has curated's actual size), with a
state-only baseline on the random subsets. Secondary (never changes the primary conclusion or
the registered model): the curation ablation and the C = 0.1 / 10 sensitivity check.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from scenario_miner.db import Tag, TrainingFrame
from scenario_miner.labels import LABEL_VERSION, MERGED_CLASSES, training_class
from scenario_miner.selection import PoolFrame, curated_subset, paired_subsets, scene_folds

# --- pre-registered values ----------------------------------------------------------------------
N_FOLDS = 5
BUDGET = 400
SEEDS = range(20)
C_PRIMARY = 1.0
SENSITIVITY_CS = (0.1, 10.0)
MAX_ITER = 5000
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
PER_TAG_FLOOR = 30  # distinct tagged test frames across all folds
FINAL_SEED = 0  # the final model's subset: seed 0 of the same selection as in the comparison

RANDOM, CURATED, STATE_ONLY = "random", "curated", "state_only"
# each is the curated rule with one step switched off (selection.curated_subset flags)
ABLATION_FLAGS: dict[str, dict[str, bool]] = {
    "curated_no_dedup": {"dedup": False},
    "curated_no_balance": {"balance": False},
    "curated_no_rare": {"rare": False},
}
ABLATION_METHODS = tuple(ABLATION_FLAGS)

SKIP_ONE_CLASS = "one class in training subset"
SKIP_NO_TEST = "no test frames"
NO_DIFFERENCE = "no measurable difference at this data size"
CURATED_BETTER = "curated better"
RANDOM_BETTER = "random better"
TIE_REASON = "no measurable difference; curated is smaller-redundancy by construction"

State = dict[str, tuple[float, float]]  # token -> (speed m/s, yaw rate rad/s) at the frame


# --- results ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    """What one fit produced; skipped fits have no metrics and empty prediction lists."""

    n_train: int
    balanced_accuracy: float | None
    macro_f1: float | None
    skipped: str | None
    y_true: list[str]
    y_pred: list[str]
    test_tags: list[frozenset[str]]


@dataclass(frozen=True)
class FitResult:
    method: str
    seed: int
    fold: int
    n_train: int
    C: float
    balanced_accuracy: float | None
    macro_f1: float | None
    skipped: str | None
    y_true: list[str]
    y_pred: list[str]
    test_tags: list[frozenset[str]]


@dataclass(frozen=True)
class MethodStats:
    """Balanced accuracy over the method's non-skipped fits (sd: sample sd, ddof = 1)."""

    mean: float | None
    sd: float | None
    n: int


@dataclass(frozen=True)
class PairedDiff:
    """Mean of per-(seed, fold) differences with its 95% bootstrap interval.

    dropped_pairs counts (seed, fold) pairs left out because one side was skipped.
    """

    mean: float | None
    ci: tuple[float, float] | None
    n_pairs: int
    dropped_pairs: int


@dataclass(frozen=True)
class ComparisonResult:
    C: float
    budget: int
    n_folds: int
    seeds: tuple[int, ...]
    cutoff: float
    stats: dict[str, MethodStats]  # random, curated (+ state_only when it was run)
    diff_mean: float | None  # curated - random
    diff_ci: tuple[float, float] | None
    n_pairs: int
    dropped_pairs: int
    per_tag: dict[str, dict[str, float | None]]  # method -> tag -> pooled balanced accuracy
    below_floor: list[str]
    skipped: int
    fits: list[FitResult]

    @property
    def state_only(self) -> MethodStats | None:
        return self.stats.get(STATE_ONLY)


@dataclass(frozen=True)
class AblationResult:
    stats: dict[str, MethodStats]
    diffs: dict[str, PairedDiff]  # ablation method - full curated, same seed and fold
    skipped: int
    fits: list[FitResult]


# --- logging ------------------------------------------------------------------------------------


class RunLogger(Protocol):
    """Where fits are recorded. start/finish frame one train-compare invocation (the caller
    calls them); run_comparison / run_ablation / run_sensitivity call log_fit for every fit."""

    def start(self, params: dict, tags: dict) -> None: ...

    def log_fit(self, result: FitResult) -> None: ...

    def finish(self, summary: dict) -> None: ...


class NullLogger:
    def start(self, params: dict, tags: dict) -> None:
        pass

    def log_fit(self, result: FitResult) -> None:
        pass

    def finish(self, summary: dict) -> None:
        pass


# --- data ---------------------------------------------------------------------------------------


def load_pool(engine: Engine, scene_names: set[str]) -> tuple[list[PoolFrame], State]:
    """Labelled, embedded training frames of the scenes, in (scene, timestamp, token) order.

    Labels are mapped to training classes (MERGED_CLASSES). Each frame carries the rule tags
    (source = 'rules') of its nearest keyframe sample. Second value: token -> (speed, yaw).
    """
    with Session(engine) as session:
        rows = session.execute(
            select(
                TrainingFrame.token,
                TrainingFrame.scene_name,
                TrainingFrame.timestamp,
                TrainingFrame.label,
                TrainingFrame.nearest_sample_token,
                TrainingFrame.embedding,
                TrainingFrame.speed_mps,
                TrainingFrame.yaw_rate,
            )
            .where(
                TrainingFrame.scene_name.in_(sorted(scene_names)),
                TrainingFrame.label.is_not(None),
                TrainingFrame.label_version == LABEL_VERSION,
                TrainingFrame.embedding.is_not(None),
                TrainingFrame.speed_mps.is_not(None),
                TrainingFrame.yaw_rate.is_not(None),
            )
            .order_by(TrainingFrame.scene_name, TrainingFrame.timestamp, TrainingFrame.token)
        ).all()
        anchors = sorted({r.nearest_sample_token for r in rows})
        tags_of: dict[str, set[str]] = {}
        for start in range(0, len(anchors), 1000):
            for sample_token, tag in session.execute(
                select(Tag.sample_token, Tag.tag).where(
                    Tag.source == "rules", Tag.sample_token.in_(anchors[start : start + 1000])
                )
            ):
                tags_of.setdefault(sample_token, set()).add(tag)

    pool = [
        PoolFrame(
            token=r.token,
            scene=r.scene_name,
            timestamp=r.timestamp,
            label=training_class(r.label),
            tags=frozenset(tags_of.get(r.nearest_sample_token, ())),
            vector=np.asarray(r.embedding, dtype=np.float64),
        )
        for r in rows
    ]
    state = {r.token: (float(r.speed_mps), float(r.yaw_rate)) for r in rows}
    return pool, state


def dataset_fingerprint(pool: Iterable[PoolFrame]) -> str:
    """sha256 of the sorted frame tokens, the label version and the class merge."""
    h = hashlib.sha256()
    for token in sorted(f.token for f in pool):
        h.update(token.encode())
        h.update(b"\n")
    h.update(f"label_version={LABEL_VERSION}\n".encode())
    h.update(f"merged_classes={json.dumps(MERGED_CLASSES, sort_keys=True)}\n".encode())
    return h.hexdigest()


# --- one fit ------------------------------------------------------------------------------------


def _features(frames: Sequence[PoolFrame], state: State, use_picture: bool) -> np.ndarray:
    """Rows: [CLIP vector..., speed, yaw] (picture) or [speed, yaw] (state only)."""
    states = np.array([state[f.token] for f in frames], dtype=np.float64).reshape(-1, 2)
    if not use_picture:
        return states
    vectors = np.vstack([np.asarray(f.vector, dtype=np.float64) for f in frames])
    return np.hstack([vectors, states])


def _model(n_features: int, C: float) -> Pipeline:
    """Standardise the two state columns (the last two); the picture passes through as is."""
    state_cols = [n_features - 2, n_features - 1]
    return Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [("state", StandardScaler(), state_cols)], remainder="passthrough"
                ),
            ),
            (
                "model",
                LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER),
            ),
        ]
    )


def balanced_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Mean recall over the classes present in y_true.

    Same value as sklearn's balanced_accuracy_score, computed directly so a predicted class
    that is absent from the test fold (common with scene folds) raises no warning.
    """
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Macro-F1 over the classes present in y_true (as balanced accuracy); a class that is
    never predicted scores 0."""
    labels = sorted(set(y_true))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def _fit(train: Sequence[PoolFrame], state: State, use_picture: bool, C: float) -> Pipeline:
    x = _features(train, state, use_picture)
    model = _model(x.shape[1], C)
    model.fit(x, [f.label for f in train])
    return model


def fit_and_score(
    train: Sequence[PoolFrame],
    test: Sequence[PoolFrame],
    state: State,
    use_picture: bool = True,
    C: float = C_PRIMARY,
) -> tuple[Score, Pipeline | None]:
    """Fit on train, score on test. Fewer than two classes in train: skipped, no model."""
    if len({f.label for f in train}) < 2:
        return Score(len(train), None, None, SKIP_ONE_CLASS, [], [], []), None
    if not test:
        return Score(len(train), None, None, SKIP_NO_TEST, [], [], []), None
    model = _fit(train, state, use_picture, C)
    y_true = [f.label for f in test]
    y_pred = [str(p) for p in model.predict(_features(test, state, use_picture))]
    score = Score(
        n_train=len(train),
        balanced_accuracy=balanced_accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        skipped=None,
        y_true=y_true,
        y_pred=y_pred,
        test_tags=[f.tags for f in test],
    )
    return score, model


def _record(
    method: str, seed: int, fold: int, C: float, score: Score, logger: RunLogger
) -> FitResult:
    result = FitResult(
        method=method,
        seed=seed,
        fold=fold,
        n_train=score.n_train,
        C=C,
        balanced_accuracy=score.balanced_accuracy,
        macro_f1=score.macro_f1,
        skipped=score.skipped,
        y_true=score.y_true,
        y_pred=score.y_pred,
        test_tags=score.test_tags,
    )
    logger.log_fit(result)
    return result


# --- statistics ---------------------------------------------------------------------------------


def bootstrap_ci(diffs: Sequence[float]) -> tuple[float, float] | None:
    """95% percentile interval of the mean: 10,000 resamples with replacement, rng seed 0."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, d.size, size=(BOOTSTRAP_RESAMPLES, d.size))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def _stats(fits: Iterable[FitResult]) -> MethodStats:
    scores = [r.balanced_accuracy for r in fits if r.balanced_accuracy is not None]
    if not scores:
        return MethodStats(None, None, 0)
    sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
    return MethodStats(float(np.mean(scores)), sd, len(scores))


def _paired(a: Iterable[FitResult], b: Iterable[FitResult]) -> PairedDiff:
    """a - b per (seed, fold); a pair with either side skipped is dropped and counted."""
    by_key = {(r.seed, r.fold): r for r in b}
    diffs: list[float] = []
    dropped = 0
    for r in a:
        other = by_key[(r.seed, r.fold)]
        if r.balanced_accuracy is None or other.balanced_accuracy is None:
            dropped += 1
            continue
        diffs.append(r.balanced_accuracy - other.balanced_accuracy)
    mean = float(np.mean(diffs)) if diffs else None
    return PairedDiff(mean, bootstrap_ci(diffs), len(diffs), dropped)


def _per_tag(
    pool: Sequence[PoolFrame], fits: Sequence[FitResult], methods: Sequence[str]
) -> tuple[dict[str, dict[str, float | None]], list[str]]:
    """Pooled balanced accuracy per tag over every run of a method, for tags carried by at
    least PER_TAG_FLOOR distinct test frames. Every pool frame is a test frame in exactly one
    fold, so that count is taken over the pool. Untagged frames are not a tag here."""
    counts = Counter(t for f in pool for t in f.tags)
    kept = sorted(t for t, n in counts.items() if n >= PER_TAG_FLOOR)
    below = sorted(t for t, n in counts.items() if n < PER_TAG_FLOOR)
    per_tag: dict[str, dict[str, float | None]] = {}
    for method in methods:
        pooled: dict[str, tuple[list[str], list[str]]] = {t: ([], []) for t in kept}
        for r in fits:
            if r.method != method or r.skipped:
                continue
            for true, pred, tags in zip(r.y_true, r.y_pred, r.test_tags, strict=True):
                for t in tags:
                    if t in pooled:
                        pooled[t][0].append(true)
                        pooled[t][1].append(pred)
        per_tag[method] = {t: balanced_accuracy(*pooled[t]) if pooled[t][0] else None for t in kept}
    return per_tag, below


# --- the runs -----------------------------------------------------------------------------------


def _folds(
    pool: Sequence[PoolFrame], n_folds: int
) -> list[tuple[list[PoolFrame], list[PoolFrame]]]:
    """(training pool, test frames) per fold; pool order is kept in both."""
    folds = scene_folds({f.scene for f in pool}, n_folds)
    out = []
    for scenes in folds:
        test_scenes = set(scenes)
        train = [f for f in pool if f.scene not in test_scenes]
        test = [f for f in pool if f.scene in test_scenes]
        out.append((train, test))
    return out


def run_comparison(
    pool: Sequence[PoolFrame],
    state: State,
    *,
    cutoff: float,
    n_folds: int = N_FOLDS,
    budget: int = BUDGET,
    seeds: Iterable[int] = SEEDS,
    logger: RunLogger | None = None,
    C: float = C_PRIMARY,
    include_state_only: bool = True,
) -> ComparisonResult:
    """Random vs curated per (seed, fold), plus the state-only baseline on the random subsets.

    Subsets come from selection.paired_subsets(train pool, budget, seed, cutoff) only, so the
    same seed and fold always give the same subsets whatever C is.
    """
    logger = logger or NullLogger()
    seeds = tuple(seeds)
    pool = list(pool)
    folds = _folds(pool, n_folds)
    fits: list[FitResult] = []
    for seed in seeds:
        for fold, (train_pool, test) in enumerate(folds):
            random, curated = paired_subsets(train_pool, budget, seed, cutoff)
            score, _ = fit_and_score(random, test, state, use_picture=True, C=C)
            fits.append(_record(RANDOM, seed, fold, C, score, logger))
            score, _ = fit_and_score(curated, test, state, use_picture=True, C=C)
            fits.append(_record(CURATED, seed, fold, C, score, logger))
            if include_state_only:
                score, _ = fit_and_score(random, test, state, use_picture=False, C=C)
                fits.append(_record(STATE_ONLY, seed, fold, C, score, logger))

    methods = [RANDOM, CURATED] + ([STATE_ONLY] if include_state_only else [])
    of = {m: [r for r in fits if r.method == m] for m in methods}
    diff = _paired(of[CURATED], of[RANDOM])
    per_tag, below = _per_tag(pool, fits, methods)
    return ComparisonResult(
        C=C,
        budget=budget,
        n_folds=n_folds,
        seeds=seeds,
        cutoff=cutoff,
        stats={m: _stats(of[m]) for m in methods},
        diff_mean=diff.mean,
        diff_ci=diff.ci,
        n_pairs=diff.n_pairs,
        dropped_pairs=diff.dropped_pairs,
        per_tag=per_tag,
        below_floor=below,
        skipped=sum(r.skipped is not None for r in fits),
        fits=fits,
    )


def _stream_id(method: str) -> int:
    """A fixed number per method name (stable across runs and Python versions)."""
    return int.from_bytes(hashlib.sha256(method.encode()).digest()[:4], "big")


def run_ablation(
    pool: Sequence[PoolFrame],
    state: State,
    *,
    n_folds: int,
    budget: int,
    seeds: Iterable[int],
    cutoff: float,
    logger: RunLogger | None,
    primary: ComparisonResult,
) -> AblationResult:
    """Secondary: the curated rule with one step off, each paired with the primary run's full
    curated fit of the same seed and fold (C = 1.0; curated is not refitted).

    Each ablation subset is drawn from its own stream, default_rng([seed, id(method)]), so the
    ablation never touches the streams of the primary subsets.
    """
    logger = logger or NullLogger()
    seeds = tuple(seeds)
    settings = (C_PRIMARY, budget, n_folds, seeds, cutoff)
    if (primary.C, primary.budget, primary.n_folds, primary.seeds, primary.cutoff) != settings:
        raise ValueError(
            "the ablation must use the primary comparison's settings (C = 1.0, budget, folds, "
            f"seeds, cut-off); primary has C={primary.C}, budget={primary.budget}, "
            f"n_folds={primary.n_folds}, seeds={primary.seeds}, cutoff={primary.cutoff}"
        )
    pool = list(pool)
    folds = _folds(pool, n_folds)
    fits: list[FitResult] = []
    for seed in seeds:
        for fold, (train_pool, test) in enumerate(folds):
            for method, flags in ABLATION_FLAGS.items():
                rng = np.random.default_rng([seed, _stream_id(method)])
                subset = curated_subset(train_pool, budget, rng, cutoff, **flags)
                score, _ = fit_and_score(subset, test, state, use_picture=True, C=C_PRIMARY)
                fits.append(_record(method, seed, fold, C_PRIMARY, score, logger))

    curated = [r for r in primary.fits if r.method == CURATED]
    of = {m: [r for r in fits if r.method == m] for m in ABLATION_METHODS}
    return AblationResult(
        stats={m: _stats(of[m]) for m in ABLATION_METHODS},
        diffs={m: _paired(of[m], curated) for m in ABLATION_METHODS},
        skipped=sum(r.skipped is not None for r in fits),
        fits=fits,
    )


def run_sensitivity(
    pool: Sequence[PoolFrame],
    state: State,
    *,
    n_folds: int,
    budget: int,
    seeds: Iterable[int],
    cutoff: float,
    logger: RunLogger | None,
    Cs: Sequence[float] = SENSITIVITY_CS,
) -> dict[float, ComparisonResult]:
    """Secondary: random vs curated again at each C, on exactly the primary subsets (no
    state-only baseline). A check of the conclusion, never a way to choose C."""
    seeds = tuple(seeds)
    return {
        c: run_comparison(
            pool,
            state,
            cutoff=cutoff,
            n_folds=n_folds,
            budget=budget,
            seeds=seeds,
            logger=logger,
            C=c,
            include_state_only=False,
        )
        for c in Cs
    }


# --- interpretation and the final model --------------------------------------------------------


def interpret(result: ComparisonResult) -> str:
    """The pre-registered rule: an interval that includes 0 means no measurable difference.
    No interval at all (every pair skipped) is reported the same way: nothing was measured."""
    if result.diff_ci is None:
        return NO_DIFFERENCE
    lo, hi = result.diff_ci
    if lo <= 0.0 <= hi:
        return NO_DIFFERENCE
    return CURATED_BETTER if lo > 0.0 else RANDOM_BETTER


def same_conclusion(primary: ComparisonResult, sensitivity: dict[float, ComparisonResult]) -> bool:
    """True when every C gives the primary's interpretation."""
    return all(interpret(r) == interpret(primary) for r in sensitivity.values())


def choose_final_method(result: ComparisonResult) -> tuple[str, str]:
    """(selection_method, selection_reason) for the registered model, from the primary result.

    Only the primary comparison may choose: C = 1.0 and the state-only baseline present (a
    sensitivity result has neither)."""
    if result.C != C_PRIMARY or STATE_ONLY not in result.stats:
        raise ValueError(
            "the final method is chosen from the primary comparison only (C = 1.0, with the "
            f"state-only baseline); got C={result.C}, methods={sorted(result.stats)}"
        )
    verdict = interpret(result)
    if verdict == NO_DIFFERENCE:
        return CURATED, TIE_REASON
    method = CURATED if verdict == CURATED_BETTER else RANDOM
    assert result.diff_ci is not None  # interpret found a difference, so there is an interval
    lo, hi = result.diff_ci
    return method, f"{verdict}: 95% interval of curated - random ({lo:+.3f}, {hi:+.3f}) excludes 0"


def train_final_model(
    pool: Sequence[PoolFrame],
    state: State,
    method: str,
    budget: int,
    cutoff: float,
    seed: int = FINAL_SEED,
) -> tuple[Pipeline, list[PoolFrame]]:
    """(model, subset): the method's subset of all scenes (same selection as in the
    comparison, random at curated's size), picture + state, C = 1.0, and the frames it was
    trained on (so the run can record exactly which ones)."""
    if method not in (RANDOM, CURATED):
        raise ValueError(f"final method must be {RANDOM!r} or {CURATED!r}, not {method!r}")
    random, curated = paired_subsets(list(pool), budget, seed, cutoff)
    subset = curated if method == CURATED else random
    if len({f.label for f in subset}) < 2:
        raise ValueError(SKIP_ONE_CLASS)
    return _fit(subset, state, use_picture=True, C=C_PRIMARY), subset
