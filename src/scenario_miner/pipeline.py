"""The Prefect flow `process_drop`: ingest -> index -> tag -> near-duplicates -> snapshot.

Every task retries 3 times (delays from settings, 5/10/20 s by default) and opens a fresh
database engine per attempt, so a connection that died in an outage is never reused. Each
task selects its own pending work, so a rerun after a failed run finishes the drop. When a
task runs out of retries the flow fails and its on_failure hook posts one alert.

`inject_outage` takes the pipeline's database route down for real (toxiproxy in Compose)
right before the index task: `short` brings it back after `outage_seconds`, `permanent`
only when the flow ends. Failures it causes are labelled "(simulated outage)".
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run as current_flow_run
from prefect.runtime import task_run as current_task_run
from prefect.utilities.annotations import quote
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.exc import OperationalError

from scenario_miner import near_duplicates
from scenario_miner.alerts import build_alert_payload, post_alert
from scenario_miner.config import Settings, get_settings
from scenario_miner.db import Scene
from scenario_miner.drops import check_drop_scenes, get_drop, load_drops
from scenario_miner.embedder import Embedder, get_embedder
from scenario_miner.index import IndexResult, index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import NuScenesTables, load_tables
from scenario_miner.outage import NoOutage, Outage, ToxiproxyOutage
from scenario_miner.snapshots import (
    SnapshotInfo,
    covering_snapshot,
    create_snapshot,
    latest_snapshot,
    snapshot_diff,
)
from scenario_miner.tagging import pending_tag_scenes, run_tagging

log = logging.getLogger(__name__)

RETRIES = 3
SIMULATED = " (simulated outage)"


@dataclass(frozen=True)
class DropResult:
    drop: str
    new_scenes: int  # scenes this run's snapshot added (0 when unchanged)
    snapshot: SnapshotInfo | None
    diff: dict | None  # snapshot_diff of the new snapshot against the previous one
    index: IndexResult | None  # the index task's last (successful) attempt
    attempts: dict[str, int]  # task name -> attempts it took; {} when no task ran
    unchanged_version: int | None  # set when a snapshot already covered the drop


# --- per-run bookkeeping (tasks run in the flow's process) ------------------------------------


@dataclass
class _RunState:
    # True only between disabling and re-enabling the injected outage, so a real failure
    # outside that window is never labelled "(simulated outage)"
    outage_active: bool = False
    attempts: dict[str, int] = field(default_factory=dict)
    failed_task: str | None = None
    failed_attempts: int = 0
    error: str = ""


_RUNS: dict[str, _RunState] = {}  # flow run id -> state, read by the tasks and the failure hook


def _run_state() -> _RunState:
    return _RUNS.setdefault(str(current_flow_run.id), _RunState())


# --- resources --------------------------------------------------------------------------------


def make_outage(settings: Settings) -> Outage:
    """The outage injector for `inject_outage` runs (tests replace it with a TCP forwarder)."""
    return ToxiproxyOutage(settings.toxiproxy_url)


def _engine(settings: Settings) -> Engine:
    """A fresh engine; pool_pre_ping discards a pooled connection that died in an outage."""
    return create_engine(
        settings.pipeline_db_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
    )


@lru_cache
def _embedder(name: str) -> Embedder:
    return get_embedder(name)  # CLIP loads once per process, not once per attempt


def _ingested_scenes(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(conn.execute(select(Scene.name)).scalars())


def _first_line(exc: BaseException) -> str:
    message = str(getattr(exc, "orig", None) or exc).strip()
    return message.splitlines()[0] if message else type(exc).__name__


def _attempt[T](name: str, work: Callable[[Engine], T]) -> T:
    """Run one task attempt on its own engine; log and record the outcome for the alert."""
    logger = get_run_logger()
    settings = get_settings()
    run = _run_state()
    attempt = current_task_run.run_count
    run.attempts[name] = attempt
    engine = _engine(settings)
    try:
        result = work(engine)
    except OperationalError as exc:
        label = SIMULATED if run.outage_active else ""
        if label:  # travels with the exception to the flow's final state (and its traceback)
            exc.add_note(SIMULATED.strip())
        run.failed_task, run.failed_attempts = name, attempt
        run.error = f"database unreachable{label}: {_first_line(exc)}"
        if attempt <= RETRIES:
            delays = settings.retry_delays
            delay = delays[min(attempt, len(delays)) - 1] if delays else 0
            next_step = f"retrying in {delay:g} s"
        else:
            next_step = "no retries left"
        logger.warning("attempt %d failed: database unreachable%s - %s", attempt, label, next_step)
        raise
    except Exception as exc:
        run.failed_task, run.failed_attempts = name, attempt
        run.error = f"{type(exc).__name__}: {_first_line(exc)}"
        raise
    finally:
        engine.dispose()
    # recovered: a later failure (in a task or the flow) must not be blamed on this task
    run.failed_task, run.failed_attempts, run.error = None, 0, ""
    if attempt > 1:
        logger.info("attempt %d succeeded", attempt)
    return result


# --- tasks ------------------------------------------------------------------------------------

_TASK_OPTIONS = dict(
    retries=RETRIES,
    retry_delay_seconds=[5, 10, 20],  # replaced by settings.retry_delays when the flow runs
    cache_policy=NO_CACHE,
    persist_result=False,
)


@task(**_TASK_OPTIONS)
def ingest_new_scenes(drop_name: str, scenes: list[str], tables: NuScenesTables) -> int:
    """Ingest the drop's scenes that are not in the database yet (one transaction)."""

    def work(engine: Engine) -> int:
        new = set(scenes) - _ingested_scenes(engine)
        if new:
            ingest(engine, tables, new)
        get_run_logger().info("%s: %d of %d scenes ingested", drop_name, len(new), len(scenes))
        return len(new)

    return _attempt("ingest_new_scenes", work)


@task(**_TASK_OPTIONS)
def index_new_frames() -> IndexResult:
    """Embed every frame without an embedding (cache first)."""
    settings = get_settings()

    def work(engine: Engine) -> IndexResult:
        result = index_frames(
            engine, _embedder(settings.embedder), settings.nuscenes_root, use_cache=True
        )
        get_run_logger().info(
            "embeddings: %d (%d from cache, %d computed)",
            result.total,
            result.cached,
            result.computed,
        )
        return result

    return _attempt("index_new_frames", work)


@task(**_TASK_OPTIONS)
def tag_new_scenes() -> dict[str, int]:
    """Tag every ingested scene without tags at the current rules version.

    All ingested scenes, not only the drop's: the snapshot holds all of them, so after a rules
    change an older scene must not enter it with stale tags.
    """
    settings = get_settings()

    def work(engine: Engine) -> dict[str, int]:
        pending = pending_tag_scenes(engine, _ingested_scenes(engine))
        counts = run_tagging(engine, settings.nuscenes_root, pending) if pending else {}
        get_run_logger().info("tagged %d scenes", len(pending))
        return counts

    return _attempt("tag_new_scenes", work)


@task(**_TASK_OPTIONS)
def mark_near_duplicates_task(cutoff: float) -> set[str]:
    """Near-duplicate frames over all ingested scenes (the next snapshot's members); read-only."""

    def work(engine: Engine) -> set[str]:
        marked = near_duplicates.mark_near_duplicates(engine, _ingested_scenes(engine), cutoff)
        get_run_logger().info("near-duplicates marked: %d (cut-off %g)", len(marked), cutoff)
        return marked

    return _attempt("mark_near_duplicates_task", work)


@task(**_TASK_OPTIONS)
def snapshot_drop(drop_name: str, cutoff: float, marked: set[str]) -> tuple[SnapshotInfo, dict]:
    """Save the next snapshot (all ingested samples) with the marked near-duplicates."""
    settings = get_settings()

    def work(engine: Engine) -> tuple[SnapshotInfo, dict]:
        info = create_snapshot(
            engine,
            settings.nuscenes_root,
            settings.nuscenes_version,
            drop_name,
            cutoff,
            _embedder(settings.embedder).identity,
            settings.repo_root,
            drops_path=settings.drops_file,
            near_duplicates=marked,
        )
        if info is None:
            # The flow checked coverage before any task ran, so the covering snapshot was
            # committed by an earlier attempt of this task that lost its connection afterwards.
            info = latest_snapshot(engine)
        get_run_logger().info("snapshot v%d saved", info.version)
        return info, snapshot_diff(engine, info.version)

    return _attempt("snapshot_drop", work)


# --- flow -------------------------------------------------------------------------------------


class _Restorer:
    """Re-enables the injected outage exactly once, whether the short-outage timer or the
    flow's `finally` gets there first (a lock makes the two callers race-free)."""

    def __init__(self, outage: Outage, run: _RunState, logger):
        self.outage = outage
        self.run = run
        self.logger = logger
        self._lock = threading.Lock()
        self.restored = False

    def restore(self) -> None:
        """Bring the database route back; a failure is logged loudly, never raised."""
        with self._lock:
            if self.restored:
                return
            try:
                self.outage.enable()
            except Exception as exc:  # noqa: BLE001 - must not mask the run's own outcome
                self.logger.error("could not re-enable the database route: %s", exc)
                return
            self.restored = True
            self.run.outage_active = False
        self.logger.info("database route back up (simulated outage over)")


def _alert_on_failure(flow, flow_run, state) -> None:
    """Flow-level on_failure hook: one alert per failed run, naming the task that gave up."""
    try:
        settings = get_settings()
        run = _RUNS.pop(str(flow_run.id), None)
        if run is not None and run.failed_task:
            task_name, attempts, error = run.failed_task, run.failed_attempts, run.error
        else:  # failed outside a task (e.g. unknown drop)
            task_name, attempts, error = flow.name, 1, state.message or "unknown error"
        payload = build_alert_payload(
            flow=flow.name,
            task=task_name,
            drop=str(flow_run.parameters.get("drop_name", "?")),
            error=error,
            attempts=attempts,
            run_url=f"{settings.prefect_ui_url.rstrip('/')}/runs/flow-run/{flow_run.id}",
        )
        post_alert(settings.alert_webhook_url, payload)
    except Exception:  # noqa: BLE001 - the alert path must never raise
        log.exception("could not build or send the failure alert")


@flow(name="process_drop", on_failure=[_alert_on_failure], persist_result=False)
def process_drop(
    drop_name: str, inject_outage: Literal["none", "short", "permanent"] = "none"
) -> DropResult:
    logger = get_run_logger()
    settings = get_settings()
    run_id = str(current_flow_run.id)
    run = _RUNS[run_id] = _RunState()

    drop = get_drop(load_drops(settings.drops_file), drop_name)
    engine = _engine(settings)
    try:
        covered = covering_snapshot(engine, set(drop.scenes))
    finally:
        engine.dispose()
    if covered is not None:
        logger.info("%s: 0 new scenes, snapshot v%d unchanged", drop_name, covered)
        _RUNS.pop(run_id, None)
        return DropResult(drop_name, 0, None, None, None, {}, covered)

    tables = load_tables(settings.nuscenes_root, settings.nuscenes_version)
    check_drop_scenes(drop, tables)  # a scene missing from the data fails before any work
    retry = {"retry_delay_seconds": list(settings.retry_delays)}
    cutoff = near_duplicates.NEAR_DUP_CUTOFF
    outage: Outage = make_outage(settings) if inject_outage != "none" else NoOutage()
    restorer = _Restorer(outage, run, logger)
    timer: threading.Timer | None = None
    try:
        ingest_new_scenes.with_options(**retry)(drop_name, list(drop.scenes), quote(tables))
        if inject_outage != "none":
            outage.disable()
            run.outage_active = True
            if inject_outage == "short":
                logger.warning(
                    "database route down for %g s before index_new_frames%s",
                    settings.outage_seconds,
                    SIMULATED,
                )
                timer = threading.Timer(settings.outage_seconds, restorer.restore)
                timer.daemon = True
                timer.start()
            else:
                logger.warning("database route down until this run ends%s", SIMULATED)
        index = index_new_frames.with_options(**retry)()
        tag_new_scenes.with_options(**retry)()
        marked = mark_near_duplicates_task.with_options(**retry)(cutoff)
        snapshot, diff = snapshot_drop.with_options(**retry)(drop_name, cutoff, marked)
    finally:
        if timer is not None:
            timer.cancel()
        if inject_outage != "none":
            restorer.restore()  # no-op when the timer already did it

    _RUNS.pop(run_id, None)
    return DropResult(
        drop=drop_name,
        new_scenes=diff["new_scenes"],
        snapshot=snapshot,
        diff=diff,
        index=index,
        attempts=dict(run.attempts),
        unchanged_version=None,
    )
