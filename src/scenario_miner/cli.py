"""`scenario-miner` command line."""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import httpx
import typer
from sqlalchemy import Engine, text

from scenario_miner.config import Settings, get_settings
from scenario_miner.db import init_db, make_engine

if TYPE_CHECKING:
    from scenario_miner.drops import Drop
    from scenario_miner.pipeline import DropResult

app = typer.Typer(help="Driving scenario miner", no_args_is_help=True)

NO_SCENES_MESSAGE = "error: no scenes ingested: run `scenario-miner demo` (or `ingest`) first"


@app.callback()
def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per HTTP request


@app.command()
def ingest() -> None:
    """Load nuScenes metadata into PostgreSQL."""
    from scenario_miner.ingest import ingest as run_ingest
    from scenario_miner.nuscenes import load_tables

    settings = get_settings()
    try:
        tables = load_tables(settings.nuscenes_root, settings.nuscenes_version)
    except FileNotFoundError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    engine = make_engine(settings.database_url)
    init_db(engine)
    for name, count in run_ingest(engine, tables).items():
        typer.echo(f"{name}: {count}")


@app.command()
def index(
    reindex: Annotated[bool, typer.Option(help="Re-embed frames that already have one")] = False,
    batch_size: Annotated[int, typer.Option(help="Images per embedding batch")] = 32,
    no_cache: Annotated[bool, typer.Option(help="Ignore the embedding cache")] = False,
) -> None:
    """Embed frames that have no embedding yet."""
    from scenario_miner.embedder import get_embedder
    from scenario_miner.index import index_frames

    settings = get_settings()
    if not settings.nuscenes_root.is_dir():
        typer.echo(f"error: nuScenes data root not found: {settings.nuscenes_root}", err=True)
        raise typer.Exit(1)
    engine = make_engine(settings.database_url)
    init_db(engine)
    embedder = get_embedder(settings.embedder)
    result = index_frames(
        engine, embedder, settings.nuscenes_root, batch_size, reindex, use_cache=not no_cache
    )
    typer.echo(
        f"embeddings: {result.total} ({result.cached} from cache, {result.computed} computed)"
    )


@app.command("embed-training-frames")
def embed_training_frames_cmd(
    no_cache: Annotated[bool, typer.Option(help="Ignore the embedding cache")] = False,
) -> None:
    """Load front-camera keyframes and sweeps and embed those without a vector."""
    from sqlalchemy import select

    from scenario_miner.db import Scene
    from scenario_miner.embedder import get_embedder
    from scenario_miner.training_frames import (
        embed_training_frames,
        load_front_frame_rows,
        sync_training_frames,
    )

    settings = get_settings()
    if not settings.nuscenes_root.is_dir():
        typer.echo(f"error: nuScenes data root not found: {settings.nuscenes_root}", err=True)
        raise typer.Exit(1)
    engine = make_engine(settings.database_url)
    init_db(engine)
    with engine.connect() as conn:
        scene_names = set(conn.execute(select(Scene.name)).scalars())
    if not scene_names:
        typer.echo(NO_SCENES_MESSAGE, err=True)
        raise typer.Exit(1)
    rows = load_front_frame_rows(settings.nuscenes_root, settings.nuscenes_version, scene_names)
    sync_training_frames(engine, rows)
    result = embed_training_frames(
        engine, get_embedder(settings.embedder), settings.nuscenes_root, use_cache=not no_cache
    )
    typer.echo(
        f"training frames: {result.total} ({result.computed} computed, {result.cached} from cache)"
    )


@app.command("label-report")
def label_report() -> None:
    """Label training frames from the CAN bus and print class counts per scene."""
    from sqlalchemy import func, select

    from scenario_miner.db import Scene, TrainingFrame
    from scenario_miner.labels import (
        CLASSES,
        LABEL_VERSION,
        label_training_frames,
        training_class,
    )

    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    with engine.connect() as conn:
        n_scenes = conn.execute(select(func.count()).select_from(Scene)).scalar_one()
        n_frames = conn.execute(select(func.count()).select_from(TrainingFrame)).scalar_one()
    if not n_scenes:
        typer.echo(NO_SCENES_MESSAGE, err=True)
        raise typer.Exit(1)
    if not n_frames:
        typer.echo(
            "error: no training frames: run `scenario-miner embed-training-frames` first", err=True
        )
        raise typer.Exit(1)
    summary = label_training_frames(engine, settings.nuscenes_root / "can_bus")
    typer.echo(f"labels {LABEL_VERSION}")
    width = max(len(name) for name in summary.per_scene)
    typer.echo(f"{'scene':<{width}} " + " ".join(f"{c:>10}" for c in CLASSES) + "    dropped")
    for scene in sorted(summary.per_scene):
        counts = summary.per_scene[scene]
        typer.echo(
            f"{scene:<{width}} "
            + " ".join(f"{counts[c]:>10}" for c in CLASSES)
            + f" {summary.dropped[scene]:>10}"
        )
    totals = summary.totals
    typer.echo(
        f"{'total':<{width}} "
        + " ".join(f"{totals[c]:>10}" for c in CLASSES)
        + f" {sum(summary.dropped.values()):>10}"
    )

    merged: dict[str, int] = {}
    for c in CLASSES:
        merged[training_class(c)] = merged.get(training_class(c), 0) + totals[c]
    typer.echo("training classes: " + ", ".join(f"{k} {v}" for k, v in merged.items()))


@app.command()
def tag() -> None:
    """Compute rule-based scenario tags for every sample."""
    from scenario_miner.tagging import run_tagging

    settings = get_settings()
    if not settings.nuscenes_root.is_dir():
        typer.echo(f"error: nuScenes data root not found: {settings.nuscenes_root}", err=True)
        raise typer.Exit(1)
    engine = make_engine(settings.database_url)
    init_db(engine)
    for name, count in run_tagging(engine, settings.nuscenes_root).items():
        typer.echo(f"{name}: {count}")


# --- pipeline: drops, demo, snapshots ---------------------------------------------------------


class OutageMode(StrEnum):
    none = "none"
    short = "short"
    permanent = "permanent"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


def render_drops_header(drops: "list[Drop]", nuscenes_version: str) -> str:
    """The demo's first line: the drops are one download split up, not real arrivals."""
    return (
        "drops: simulated arrival of recordings "
        f"(nuScenes {nuscenes_version} split into {len(drops)} drops by scene name)"
    )


def render_unchanged(result: "DropResult") -> str:
    """The line for a drop an existing snapshot already covers."""
    return f"{result.drop}: 0 new scenes, snapshot v{result.unchanged_version} unchanged"


def render_drop_summary(result: "DropResult", run_url: str | None) -> list[str]:
    """The terminal summary of a drop that produced a new snapshot."""
    diff, snap = result.diff or {}, result.snapshot
    lines = [
        f"{result.drop}: {_plural(result.new_scenes, 'new scene')}, "
        f"{diff.get('new_frames', 0):,} frames"
    ]
    if result.index is not None:
        index = result.index
        lines.append(
            f"  embeddings: {index.total:,} ({index.cached:,} from cache, "
            f"{index.computed:,} computed)"
        )
    deltas = sorted(diff.get("tag_deltas", {}).items(), key=lambda td: (-td[1], td[0]))
    new_tags = ", ".join(f"{tag} {delta:+,d}" for tag, delta in deltas if delta)
    lines.append(f"  new tags: {new_tags or 'none'}")
    lines.append(f"  near-duplicates marked: {diff.get('near_duplicates_marked', 0):,}")
    if snap is not None:
        lines.append(
            f"  snapshot v{snap.version} saved (code {snap.code_fingerprint[:7]}, "
            f"{snap.rules_version}, {snap.embedder})"
        )
    if run_url:
        lines.append(f"  dashboard: {run_url}")
    return lines


# Live terminal output while a flow runs. Our own run-log lines at WARNING and up (attempt
# failures, the outage notices) are shown, plus the INFO lines of these functions (a recovered
# attempt, the database route coming back). Prefect's engine messages (state changes, raw
# driver errors, tracebacks) only go to the dashboard, which keeps every log line.
_PKG_DIR = Path(__file__).resolve().parent
_RUN_LOGGERS = ("prefect.flow_runs", "prefect.task_runs")
_LIVE_INFO_FUNCS = frozenset({"_attempt", "restore"})


class _LiveFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.name.startswith(_RUN_LOGGERS):
            ours = Path(record.pathname).resolve().is_relative_to(_PKG_DIR)
            return ours and (
                record.levelno >= logging.WARNING or record.funcName in _LIVE_INFO_FUNCS
            )
        return record.levelno >= logging.WARNING  # other Prefect loggers: problems only


class _EchoHandler(logging.Handler):
    """Indented message only (no timestamp, no traceback), to the current stdout."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            prefix = "  " if record.name.startswith(_RUN_LOGGERS) else "  prefect: "
            typer.echo(prefix + record.getMessage())
        except Exception:  # noqa: BLE001 - logging must never break the run
            self.handleError(record)


@contextmanager
def _quiet_libraries() -> Iterator[None]:
    """Keep library INFO chatter (CLIP model loading, per-batch embedding progress) out of the
    terminal. (The Hugging Face Hub's own warnings are set by HF_HUB_VERBOSITY in Compose: the
    library resets its logger level when it is first imported.)"""
    root = logging.getLogger()
    saved = root.level
    root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.setLevel(saved)


@contextmanager
def _live_run_output() -> Iterator[None]:
    """Route Prefect's console output through _LiveFilter for the duration of a flow run."""
    prefect_logger = logging.getLogger("prefect")
    handler = _EchoHandler()
    handler.addFilter(_LiveFilter())
    saved = prefect_logger.propagate
    prefect_logger.addHandler(handler)
    prefect_logger.propagate = False
    try:
        with _quiet_libraries():
            yield
    finally:
        prefect_logger.removeHandler(handler)
        prefect_logger.propagate = saved


def ensure_route_up(toxiproxy_url: str) -> str | None:
    """Re-enable the pipeline's database route if a killed run left it down (toxiproxy).

    No-op (None) when no toxiproxy is configured or reachable; otherwise returns a line to
    print when it had to act."""
    from scenario_miner.outage import ToxiproxyOutage

    if not toxiproxy_url:
        return None
    proxy = ToxiproxyOutage(toxiproxy_url, timeout=2.0)
    try:
        if proxy.is_enabled():
            return None
    except (httpx.HTTPError, ValueError, KeyError):
        return None  # no toxiproxy here (e.g. outside Compose): nothing to repair
    try:
        proxy.enable()
    except httpx.HTTPError as exc:
        return f"database route is down and could not be re-enabled: {type(exc).__name__}"
    return "database route was left down by an interrupted run - re-enabled it"


def inbox_alerts_url(webhook_url: str) -> str | None:
    """`GET /alerts` of the local alert inbox the webhook posts to, or None for another target
    (such as Slack)."""
    try:
        url = httpx.URL(webhook_url)
    except Exception:  # noqa: BLE001
        return None
    path = url.path.rstrip("/")
    return str(url.copy_with(path=path + "s")) if path.endswith("/alert") else None


def _echo_alert(webhook_url: str, flow_run_id: str) -> None:
    """Show the alert this failed run sent, read back from the alert inbox."""
    inbox = inbox_alerts_url(webhook_url)
    if inbox is None:
        typer.echo("alert sent to the configured webhook (not the local alert inbox)")
        return
    where = f"{httpx.URL(inbox).scheme}://{httpx.URL(inbox).netloc.decode()}"
    try:
        response = httpx.get(inbox, timeout=5.0)
        response.raise_for_status()
        alerts = response.json()
    except Exception as exc:  # noqa: BLE001 - the run already failed; never crash here
        typer.echo(
            f"alert inbox not reachable at {where} ({type(exc).__name__}); "
            "start it with `docker compose up -d alert-inbox`"
        )
        return
    mine = [a for a in alerts if flow_run_id in str(a.get("run_url", ""))]
    if mine:
        typer.echo(f"alert received: {mine[-1].get('text', '')}")
    else:
        typer.echo(f"no alert for this run in the alert inbox at {where}")


def _failure_reason(exc: object) -> str:
    """Why a run failed, labelled "(simulated outage)" when the pipeline marked the final
    failure as caused by the injected outage (a note on the exception)."""
    from sqlalchemy.exc import OperationalError

    if isinstance(exc, OperationalError):
        simulated = "(simulated outage)" in getattr(exc, "__notes__", [])
        return "database unreachable" + (" (simulated outage)" if simulated else "")
    if isinstance(exc, BaseException):
        message = str(exc).strip().splitlines()
        return f"{type(exc).__name__}: {message[0]}" if message else type(exc).__name__
    return str(exc)


def _prepare_pipeline(settings: Settings) -> None:
    """Before any run: schema up to date (the flow does not create tables) and the database
    route through toxiproxy up, in case an earlier run was killed mid-outage."""
    engine = make_engine(settings.database_url)
    try:
        init_db(engine)
    finally:
        engine.dispose()
    message = ensure_route_up(settings.toxiproxy_url)
    if message:
        typer.echo(message)


def _check_drop(settings: Settings, name: str) -> None:
    from scenario_miner.drops import get_drop, load_drops

    try:
        get_drop(load_drops(settings.drops_file), name)
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _run_drop(settings: Settings, name: str, outage: OutageMode) -> bool:
    """Run the flow for one drop, print its summary; False when the run failed."""
    from scenario_miner.pipeline import process_drop

    typer.echo(f"running {name} ...")
    with _live_run_output():
        state = process_drop(name, outage.value, return_state=True)
    run_id = str(state.state_details.flow_run_id)
    run_url = f"{settings.prefect_ui_url.rstrip('/')}/runs/flow-run/{run_id}"
    if not state.is_completed():
        reason = _failure_reason(state.result(raise_on_failure=False))
        typer.echo(f"{name}: run failed - {reason}")
        typer.echo(f"  dashboard: {run_url}")
        _echo_alert(settings.alert_webhook_url, run_id)
        return False
    result: DropResult = state.result()
    if result.unchanged_version is not None:
        typer.echo(render_unchanged(result))
        if outage is not OutageMode.none:  # the flow stops before any outage is set up
            typer.echo(
                f"  no outage injected: {name} is already covered by snapshot "
                f"v{result.unchanged_version} (run scenario-miner reset-demo --yes to start over)"
            )
    else:
        for line in render_drop_summary(result, run_url):
            typer.echo(line)
    return True


@app.command("run-drop")
def run_drop(
    name: Annotated[str, typer.Argument(help="Drop name from drops.toml, e.g. drop1")],
    inject_outage: Annotated[
        OutageMode,
        typer.Option(help="Take the database route down for real before indexing"),
    ] = OutageMode.none,
) -> None:
    """Process one data drop with the Prefect flow and print its summary."""
    settings = get_settings()
    _check_drop(settings, name)
    _prepare_pipeline(settings)
    if not _run_drop(settings, name, inject_outage):
        raise typer.Exit(1)


@app.command()
def demo(
    inject_outage: Annotated[
        bool, typer.Option("--inject-outage", help="Short simulated outage during drop 2")
    ] = False,
) -> None:
    """The two-minute demo: drop 1, drop 2 (optionally through an outage), drop 1 again."""
    from scenario_miner.drops import load_drops

    settings = get_settings()
    drops = load_drops(settings.drops_file)
    if len(drops) < 2:
        typer.echo(f"error: the demo needs two drops in {settings.drops_file}", err=True)
        raise typer.Exit(1)
    typer.echo(render_drops_header(drops, settings.nuscenes_version))
    first, second = drops[0].name, drops[1].name
    plan = [
        (first, OutageMode.none),
        (second, OutageMode.short if inject_outage else OutageMode.none),
        (first, OutageMode.none),
    ]
    _prepare_pipeline(settings)
    for name, outage in plan:
        if not _run_drop(settings, name, outage):
            raise typer.Exit(1)


@app.command("train-compare")
def train_compare_cmd(
    budget: Annotated[int, typer.Option(help="Training frames per fit")] = 400,
    seeds: Annotated[int, typer.Option(help="Number of repeats (seeds 0..n-1)")] = 20,
    folds: Annotated[int, typer.Option(help="Scene folds")] = 5,
) -> None:
    """Curated vs random training subsets, the pre-registered experiment (Prefect flow + MLflow)."""
    from scenario_miner.tracking import TrackingUnavailable, check_reachable
    from scenario_miner.training_flow import render_report, train_compare

    settings = get_settings()
    try:  # before any work: not after hundreds of fits
        check_reachable(settings.mlflow_tracking_uri)
    except TrackingUnavailable as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    engine = make_engine(settings.database_url)
    try:
        init_db(engine)
    finally:
        engine.dispose()
    typer.echo("scenario-miner train-compare")
    with _live_run_output():
        state = train_compare(budget=budget, seeds=seeds, n_folds=folds, return_state=True)
    if not state.is_completed():
        reason = _failure_reason(state.result(raise_on_failure=False))
        typer.echo(f"error: train-compare failed - {reason}", err=True)
        raise typer.Exit(1)
    for line in render_report(state.result(), settings.mlflow_ui_url):
        typer.echo(line)


@app.command("vlm-tag")
def vlm_tag_cmd(
    limit: Annotated[int | None, typer.Option(help="Process at most this many pictures")] = None,
) -> None:
    """Ask the VLM yes/no questions about each front-camera picture (runs in the `vlm` service)."""
    from scenario_miner.vlm import get_vlm, prompt_hash, run_vlm_tagging, vlm_version

    settings = get_settings()
    try:
        model = get_vlm(settings)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    engine = _engine(settings)
    typer.echo(f"vlm version: {vlm_version(model)} (prompt {prompt_hash()})")
    result = run_vlm_tagging(engine, model, settings.nuscenes_root, limit=limit)
    typer.echo(
        f"answered {result.answered}, skipped {result.skipped_existing} already answered, "
        f"unparseable {result.unparseable}, unreadable {result.unreadable}"
    )


@app.command("vlm-report")
def vlm_report_cmd(
    version: Annotated[
        str | None, typer.Option(help="VLM version (default: built from the settings)")
    ] = None,
    judging: Annotated[
        Path, typer.Option(help="The owner's judging of VLM/rule disagreements")
    ] = Path(".superpowers/vlm-check/judging.md"),
    week2_judging: Annotated[
        Path, typer.Option(help="The owner's week 2 judgements of rule hits")
    ] = Path(".superpowers/tag-check/judging.md"),
) -> None:
    """Report the VLM's tags against the owner's judgements and against the rules."""
    from scenario_miner import vlm_report as r
    from scenario_miner.vlm import VISUAL_TAGS

    settings = get_settings()
    version = version or r.default_version(settings)
    engine = _engine(settings)
    n_pictures = r.picture_count(engine, version)
    if not n_pictures:
        typer.echo(f"error: no usable VLM answers for version {version}", err=True)
        raise typer.Exit(1)
    model, revision, phash = r.split_version(version)
    typer.echo(f"model {model}@{revision} · prompt {phash} · {n_pictures} front pictures")
    if week2_judging.exists():
        excluded: dict[str, int] = {}
        agree = r.agreement_with_owner(engine, version, r.parse_judging(week2_judging), excluded)
        parts = [f"{t} {agree[t][0]}/{agree[t][1]}" for t in VISUAL_TAGS if t in agree]
        typer.echo("agreement with owner on judged rule hits: " + " · ".join(parts))
        if excluded:
            typer.echo(
                "  not counted (no usable VLM answer): "
                + ", ".join(f"{t} {n}" for t, n in excluded.items())
            )
    else:
        typer.echo(f"agreement with owner: no judging file at {week2_judging}")
    overall = r.overall_agreement(engine, version)
    typer.echo(
        "VLM and rules say the same on: "
        + " · ".join(f"{t} {a}/{n}" for t, (a, n) in overall.items())
    )
    typer.echo(
        f"pictures x tags where VLM and rules disagree: {len(r.disagreements(engine, version))}"
    )
    key_path = judging.with_name("key.json")
    if judging.exists() and key_path.exists():
        n, rules_right, vlm_right = r.score_disagreements(
            r.load_key(key_path), r.parse_judging(judging)
        )
        if n:
            typer.echo(
                "where VLM and rules disagree (owner-judged): "
                f"rules right {rules_right}/{n} · VLM right {vlm_right}/{n}"
            )
        else:
            typer.echo("where VLM and rules disagree: not judged yet")
    else:
        typer.echo("where VLM and rules disagree: no judging file yet")


def _version(value: str) -> int:
    match = re.fullmatch(r"v?(\d+)", value.strip())
    if not match:
        raise typer.BadParameter(f"expected a snapshot version like v2 or 2, got {value!r}")
    return int(match.group(1))


def _engine(settings: Settings) -> Engine:
    engine = make_engine(settings.database_url)
    init_db(engine)
    return engine


@app.command("snapshots")
def list_snapshot_versions() -> None:
    """List the dataset snapshots."""
    from scenario_miner.snapshots import list_snapshots

    snaps = list_snapshots(_engine(get_settings()))
    if not snaps:
        typer.echo("no snapshots yet: run `scenario-miner run-drop drop1`")
        return
    header = [
        "version",
        "drop",
        "created (UTC)",
        "scenes",
        "frames",
        "near-duplicates",
        "code",
        "git",
    ]
    rows = [
        [
            f"v{s.version}",
            s.drop_name,
            s.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S") if s.created_at else "-",
            f"{s.counts.get('scenes', 0):,}",
            f"{s.counts.get('frames', 0):,}",
            f"{s.counts.get('near_duplicates', 0):,}",
            s.code_fingerprint[:7],
            s.git_commit[:7],
        ]
        for s in snaps
    ]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        typer.echo("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())


@app.command()
def verify(
    version: Annotated[str, typer.Argument(help="Snapshot version, e.g. v2")],
) -> None:
    """Rebuild a snapshot's results from its recorded inputs and compare (exit 1 on mismatch)."""
    from scenario_miner.embedder import get_embedder
    from scenario_miner.snapshots import verify_snapshot

    number = _version(version)
    settings = get_settings()
    with _quiet_libraries():
        result = verify_snapshot(
            _engine(settings),
            settings.nuscenes_root,
            settings.nuscenes_version,
            number,
            get_embedder(settings.embedder),
            settings.repo_root,
        )
    for line in result.lines:
        typer.echo(line)
    if not result.ok:
        raise typer.Exit(1)


@app.command("export-snapshot")
def export_snapshot(
    version: Annotated[str, typer.Argument(help="Snapshot version, e.g. v2")],
    out_dir: Annotated[Path, typer.Option(help="Directory for v<N>.json")] = Path("snapshots"),
) -> None:
    """Write a snapshot's readable JSON manifest (tokens and hashes, no images)."""
    from scenario_miner.snapshots import export_manifest

    number = _version(version)
    try:
        path = export_manifest(_engine(get_settings()), number, out_dir)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"wrote {path}")


# Children before parents (foreign keys); embedding_cache is kept on purpose.
# training_frames has no foreign key and is kept (its embeddings, like the cache); train-compare
# reads only the latest snapshot's scenes from it.
RESET_TABLES = (
    "snapshot_near_duplicates",
    "snapshot_members",
    "snapshots",
    "frame_similarity",
    "processed_steps",
    "tags",
    "ego_states",
    "annotations",
    "frames",
    "vlm_answers",  # points at samples
    "samples",
    "scenes",
)
VLM_COST = "vlm_answers holds the VLM's answers: rerunning `vlm-tag` takes about 2 hours on the GPU"


@app.command("reset-demo")
def reset_demo(
    yes: Annotated[bool, typer.Option("--yes", help="Really delete")] = False,
) -> None:
    """Empty the ingested data, tags, VLM answers and snapshots for a fresh demo; keeps the
    embedding cache. Rerunning the VLM afterwards takes about 2 hours on the GPU."""
    engine = _engine(get_settings())
    with engine.connect() as conn:
        counts = {t: conn.execute(text(f"SELECT count(*) FROM {t}")).scalar() for t in RESET_TABLES}
        cached = conn.execute(text("SELECT count(*) FROM embedding_cache")).scalar()
    if not yes:
        typer.echo("reset-demo would delete every row of:")
        for table, n in counts.items():
            typer.echo(f"  {table}: {n:,}")
        typer.echo(f"kept: embedding_cache ({cached:,} cached embeddings)")
        typer.echo(f"note: {VLM_COST}")
        typer.echo("nothing deleted; run `scenario-miner reset-demo --yes` to delete")
        raise typer.Exit(1)
    with engine.begin() as conn:
        for table in RESET_TABLES:
            conn.execute(text(f"DELETE FROM {table}"))
    typer.echo("deleted: " + ", ".join(f"{t} {n:,}" for t, n in counts.items()))
    typer.echo(f"kept: embedding_cache ({cached:,} cached embeddings)")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Run the search API."""
    import uvicorn

    uvicorn.run("scenario_miner.api:app_factory", factory=True, host=host, port=port)


if __name__ == "__main__":
    app()
