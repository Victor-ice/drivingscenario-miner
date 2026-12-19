"""The Prefect flow `train_compare`: the pre-registered curated-vs-random experiment end to end.

prepare (sync + embed + label the front frames) -> primary comparison -> secondary analyses
(ablation, C sensitivity) -> final model registered as `next-move`. Every fit is one MLflow
child run under one parent run; both carry the lineage tags. The registered model depends only
on the primary comparison; the secondary analyses are logged and printed, labelled "secondary",
and never change it. Its exact training frames are logged as training_frames.json.

Fitting runs with one BLAS thread (threadpoolctl). lbfgs with several threads can add floats in
a different order from run to run, so the same seeds would give numbers that differ in the last
digits; one thread makes a rerun bit-identical (and the fits are tiny, so nothing is lost).
"""

import contextlib
import io
import logging
from dataclasses import dataclass

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.utilities.annotations import quote
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session
from threadpoolctl import threadpool_limits

from scenario_miner import experiment as xp
from scenario_miner.config import get_settings
from scenario_miner.db import Sample, Scene, SnapshotMember, TrainingFrame, make_engine
from scenario_miner.embedder import get_embedder
from scenario_miner.labels import LABEL_VERSION, LabelSummary, label_training_frames
from scenario_miner.snapshots import (
    SnapshotInfo,
    code_fingerprint,
    latest_snapshot,
    read_git_commit,
)
from scenario_miner.tracking import (
    MODEL_NAME,
    MlflowLogger,
    check_reachable,
    register_final_model,
    training_code_fingerprint,
)
from scenario_miner.training_frames import (
    embed_training_frames,
    load_front_frame_rows,
    sync_training_frames,
)

log = logging.getLogger(__name__)

MODEL_DESCRIPTION = "logistic_regression C=1.0 class_weight=balanced"
NO_SNAPSHOT = "no snapshot yet: run `scenario-miner demo` first"
_TASK_OPTIONS = dict(cache_policy=NO_CACHE, persist_result=False)


class NoSnapshotError(ValueError):
    """There is no snapshot to train on."""


@dataclass(frozen=True)
class TrainCompareResult:
    snapshot: SnapshotInfo
    n_frames: int
    n_scenes: int
    n_inherited: int  # frames whose nearest keyframe carries rule tags
    n_untagged: int  # frames whose nearest keyframe carries none
    dropped: int  # frames left out because the CAN bus could not label them
    label_version: str
    dataset_fingerprint: str
    primary: xp.ComparisonResult
    ablation: xp.AblationResult
    sensitivity: dict[float, xp.ComparisonResult]
    same_conclusion: bool
    interpretation: str
    final_method: str
    final_reason: str
    final_n_train: int
    model_version: str
    experiment_id: str
    parent_run_id: str


@dataclass(frozen=True)
class Prepared:
    pool: list
    state: dict
    labels: LabelSummary
    embedder_identity: str


def _snapshot_scenes(engine: Engine, version: int) -> set[str]:
    with Session(engine) as session:
        return set(
            session.scalars(
                select(Scene.name)
                .join(Sample, Sample.scene_token == Scene.token)
                .join(SnapshotMember, SnapshotMember.sample_token == Sample.token)
                .where(SnapshotMember.version == version)
                .distinct()
            )
        )


@task(**_TASK_OPTIONS)
def prepare_training_frames(scenes: list[str], snapshot_embedder: str) -> Prepared:
    """Sync, embed and label the front frames of the scenes; load the labelled pool."""
    logger = get_run_logger()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    try:
        rows = load_front_frame_rows(settings.nuscenes_root, settings.nuscenes_version, set(scenes))
        sync_training_frames(engine, rows)
        with Session(engine) as session:
            missing = session.scalar(
                select(func.count())
                .select_from(TrainingFrame)
                .where(TrainingFrame.embedding.is_(None))
            )
        identity = snapshot_embedder
        if missing:  # load the embedder only when there is something to embed
            embedder = get_embedder(settings.embedder)
            identity = embedder.identity
            result = embed_training_frames(engine, embedder, settings.nuscenes_root, use_cache=True)
            logger.info("embedded %d frames (%d from cache)", result.computed, result.cached)
        labels = label_training_frames(engine, settings.nuscenes_root / "can_bus")
        pool, state = xp.load_pool(engine, set(scenes))
    finally:
        engine.dispose()
    logger.info(
        "%d labelled frames in %d scenes; %d dropped for missing CAN",
        len(pool),
        len({f.scene for f in pool}),
        sum(labels.dropped.values()),
    )
    return Prepared(pool, state, labels, identity)


@task(**_TASK_OPTIONS)
def run_comparison_task(pool, state, logger, budget: int, n_folds: int, seeds: int, cutoff: float):
    """Primary: random vs curated, plus the state-only baseline (C = 1.0)."""
    with threadpool_limits(limits=1):
        result = xp.run_comparison(
            pool,
            state,
            n_folds=n_folds,
            budget=budget,
            seeds=range(seeds),
            cutoff=cutoff,
            logger=logger,
        )
    get_run_logger().info("primary comparison done: %d fits", len(result.fits))
    return result


@task(**_TASK_OPTIONS)
def run_secondary_task(
    pool, state, logger, primary, budget: int, n_folds: int, seeds: int, cutoff: float
):
    """Secondary: the curation ablation and the C = 0.1 / 10 check. Never changes the primary."""
    settings = dict(n_folds=n_folds, budget=budget, seeds=range(seeds), cutoff=cutoff)
    with threadpool_limits(limits=1):
        ablation = xp.run_ablation(pool, state, logger=logger, primary=primary, **settings)
        sensitivity = xp.run_sensitivity(pool, state, logger=logger, **settings)
    get_run_logger().info("secondary analyses done")
    return ablation, sensitivity


def training_frames_record(
    subset, method: str, seed: int, budget: int, cutoff: float, tags: dict
) -> dict:
    """The final model's training frames as logged (training_frames.json): the exact tokens,
    sorted, with the method, seed and settings that selected them from the snapshot's pool."""
    return {
        "method": method,
        "seed": seed,
        "budget": budget,
        "cutoff": cutoff,
        "snapshot_version": int(tags["snapshot_version"]),
        "dataset_fingerprint": tags["dataset_fingerprint"],  # the whole pool drawn from
        "training_frames_fingerprint": xp.dataset_fingerprint(subset),  # these frames only
        "label_version": tags["label_version"],
        "n_frames": len(subset),
        "tokens": sorted(f.token for f in subset),
    }


@task(**_TASK_OPTIONS)
def register_final_model_task(
    pool, state, primary, budget: int, cutoff: float, tracking_uri: str, tags: dict, run_id: str
) -> tuple[str, str, str, int]:
    """Train the final model from the PRIMARY comparison's choice and register it, with its
    exact training frames (training_frames.json), method and seed recorded on the run.
    Returns (method, reason, model version, training size)."""
    method, reason = xp.choose_final_method(primary)
    seed = xp.FINAL_SEED
    with threadpool_limits(limits=1):
        model, subset = xp.train_final_model(pool, state, method, budget, cutoff, seed=seed)
    n_train = len(subset)
    record = training_frames_record(subset, method, seed, budget, cutoff, tags)
    chatter = io.StringIO()  # MLflow prints "Successfully registered model ..." to stderr
    with contextlib.redirect_stderr(chatter):
        version = register_final_model(
            tracking_uri,
            model,
            {
                **tags,
                "selection_method": method,
                "selection_seed": str(seed),
                "selection_reason": reason,
                "n_train": str(n_train),
                "training_frames_fingerprint": record["training_frames_fingerprint"],
            },
            params={"final_method": method, "final_seed": seed, "final_n_train": n_train},
            run_id=run_id,
            artifacts={"training_frames.json": record},
        )
    get_run_logger().info("registered %s v%s (%s, %d frames)", MODEL_NAME, version, method, n_train)
    return method, reason, version, n_train


def _summary(primary: xp.ComparisonResult, n_frames: int, dropped: int) -> dict:
    s: dict = {"n_frames": n_frames, "dropped_missing_can": dropped}
    for method, stats in primary.stats.items():
        s[f"{method}_balanced_accuracy_mean"] = stats.mean
        s[f"{method}_balanced_accuracy_sd"] = stats.sd
    s["diff_curated_minus_random"] = primary.diff_mean
    if primary.diff_ci is not None:
        s["diff_ci_low"], s["diff_ci_high"] = primary.diff_ci
    s["n_pairs"] = primary.n_pairs
    s["skipped_fits"] = primary.skipped
    return s


@flow(name="train_compare", persist_result=False)
def train_compare(budget: int = xp.BUDGET, seeds: int = 20, n_folds: int = xp.N_FOLDS):
    logger = get_run_logger()
    settings = get_settings()
    check_reachable(settings.mlflow_tracking_uri)

    engine = make_engine(settings.database_url)
    try:
        snapshot = latest_snapshot(engine)
        if snapshot is None:
            raise NoSnapshotError(NO_SNAPSHOT)
        scenes = sorted(_snapshot_scenes(engine, snapshot.version))
    finally:
        engine.dispose()
    cutoff = snapshot.near_dup_cutoff
    logger.info(
        "snapshot v%d: %d scenes, near-duplicate cut-off %g", snapshot.version, len(scenes), cutoff
    )

    prep = prepare_training_frames(scenes, snapshot.embedder)
    pool, state = prep.pool, prep.state
    fingerprint = xp.dataset_fingerprint(pool)
    dropped = sum(prep.labels.dropped.values())
    src_root = settings.repo_root / "src" / "scenario_miner"
    tags = {
        "snapshot_version": snapshot.version,
        "dataset_fingerprint": fingerprint,
        "label_version": LABEL_VERSION,
        "code_fingerprint": code_fingerprint(src_root),  # week 1-3 dataset code
        "training_code_fingerprint": training_code_fingerprint(src_root),  # week 4 training code
        "git_commit": read_git_commit(settings.repo_root),
        "embedder": prep.embedder_identity,
    }
    params = {
        "budget": budget,
        "n_folds": n_folds,
        "seeds": f"0-{seeds - 1}",
        "cutoff": cutoff,
        "model": MODEL_DESCRIPTION,
    }
    with MlflowLogger(settings.mlflow_tracking_uri) as tracker:
        tracker.start(params, tags)
        args = dict(budget=budget, cutoff=cutoff)
        primary = run_comparison_task(
            quote(pool), quote(state), quote(tracker), n_folds=n_folds, seeds=seeds, **args
        )
        ablation, sensitivity = run_secondary_task(
            quote(pool),
            quote(state),
            quote(tracker),
            quote(primary),
            n_folds=n_folds,
            seeds=seeds,
            **args,
        )
        # before finish(), inside the with block: a failed registration ends the run FAILED
        method, reason, version, n_train = register_final_model_task(
            quote(pool),
            quote(state),
            quote(primary),
            tracking_uri=settings.mlflow_tracking_uri,
            tags={k: str(v) for k, v in tags.items()},
            run_id=tracker.parent_run_id,
            **args,
        )
        tracker.finish(_summary(primary, len(pool), dropped))

    return TrainCompareResult(
        snapshot=snapshot,
        n_frames=len(pool),
        n_scenes=len({f.scene for f in pool}),
        n_inherited=sum(bool(f.tags) for f in pool),
        n_untagged=sum(not f.tags for f in pool),
        dropped=dropped,
        label_version=LABEL_VERSION,
        dataset_fingerprint=fingerprint,
        primary=primary,
        ablation=ablation,
        sensitivity=sensitivity,
        same_conclusion=xp.same_conclusion(primary, sensitivity),
        interpretation=xp.interpret(primary),
        final_method=method,
        final_reason=reason,
        final_n_train=n_train,
        model_version=version,
        experiment_id=tracker.experiment_id,
        parent_run_id=tracker.parent_run_id,
    )


# --- the terminal report ------------------------------------------------------------------------


def _num(value: float | None, places: int = 2, sign: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{places}f}" if sign else f"{value:.{places}f}"


def _mean_sd(stats: xp.MethodStats) -> str:
    return f"{_num(stats.mean)} ± {_num(stats.sd)}"


def _interval(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"{_num(ci[0], 3, True)} … {_num(ci[1], 3, True)}"


def _diff(mean: float | None, ci: tuple[float, float] | None) -> str:
    return f"{_num(mean, 3, True)} (95% interval {_interval(ci)})"


def _short(mean: float | None, ci: tuple[float, float] | None) -> str:
    return f"{_num(mean, 3, True)} ({_interval(ci)})"


def render_report(result: TrainCompareResult, ui_url: str) -> list[str]:
    """The train-compare output block (numbers: 2 places for means and sds, 3 for differences)."""
    p = result.primary
    snap = result.snapshot
    lines = [
        f"  snapshot v{snap.version} (code {snap.code_fingerprint[:7]}) · "
        f"{result.n_frames:,} front frames · {result.n_scenes} scenes · "
        f"labels {result.label_version}",
        f"  budget {p.budget} frames · {p.n_folds} scene folds · {len(p.seeds)} repeats · "
        "logistic regression on CLIP + speed + yaw rate",
        "                 balanced accuracy (mean ± sd over repeats x folds)",
    ]
    if p.state_only is not None:
        lines.append(f"  state only (no picture)  {_mean_sd(p.state_only)}")
    lines.append(f"  random         {_mean_sd(p.stats[xp.RANDOM])}")
    lines.append(
        f"  curated        {_mean_sd(p.stats[xp.CURATED])}      difference "
        f"{_diff(p.diff_mean, p.diff_ci)}"
    )
    lines.append(f"  result: {result.interpretation}")
    if p.skipped:
        lines.append(f"  skipped fits (one class in the training subset): {p.skipped}")
    names = "  ".join(
        f"{m.removeprefix('curated_')} {_short(d.mean, d.ci)}" for m, d in _ablation(result)
    )
    lines.append(f"  secondary: ablation vs curated   {names}")
    cs = sorted(result.sensitivity)
    lines.append(
        "  secondary: C = "
        + " / ".join(f"{c:g}" for c in cs)
        + "           difference "
        + " / ".join(
            _short(result.sensitivity[c].diff_mean, result.sensitivity[c].diff_ci) for c in cs
        )
        + f"   same conclusion: {'yes' if result.same_conclusion else 'no'}"
    )
    lines.extend(_by_scenario(p))
    lines.append(
        f"  final model: {result.final_method} on {result.final_n_train} frames "
        f"({result.final_reason})"
    )
    lines.append(
        f"  frames with inherited tags: {result.n_inherited:,} · carrying none: "
        f"{result.n_untagged:,} · dropped for missing CAN: {result.dropped:,}"
    )
    lines.append(
        f"  MLflow: {ui_url.rstrip('/')}/#/experiments/{result.experiment_id}   "
        f"model registered: {MODEL_NAME} v{result.model_version}"
    )
    return lines


def _ablation(result: TrainCompareResult):
    return [(m, result.ablation.diffs[m]) for m in xp.ABLATION_METHODS]


def _by_scenario(p: xp.ComparisonResult) -> list[str]:
    methods = [m for m in (xp.STATE_ONLY, xp.RANDOM, xp.CURATED) if m in p.per_tag]
    tags = sorted(next(iter(p.per_tag.values()), {}))
    out = [
        f"  by scenario (pooled balanced accuracy; tags with at least {xp.PER_TAG_FLOOR} tagged "
        "test frames):"
    ]
    if tags:
        width = max(len(t) for t in tags)
        out.append(f"    {'':<{width}}  " + "  ".join(f"{m:>10}" for m in methods))
        for t in tags:
            out.append(
                f"    {t:<{width}}  " + "  ".join(f"{_num(p.per_tag[m][t]):>10}" for m in methods)
            )
    else:
        out.append("    none: no tag reaches the floor")
    if p.below_floor:
        out.append("  below the floor, not reported: " + ", ".join(p.below_floor))
    return out
