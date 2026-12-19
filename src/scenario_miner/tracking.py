"""MLflow tracking for the week 4 experiment: one parent run per train-compare invocation, one
child run per fit, and the final model registered as `next-move`.

Child runs carry five params, two metrics and the parent's lineage tags (snapshot version,
fingerprints, label version, ...), no prediction lists and no model files. Each run is written
with one batched call (params, metrics and tags together) instead of one HTTP round trip per
value.
"""

import hashlib
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import mlflow
import sklearn
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID

from scenario_miner.experiment import FitResult

# One line per run on stdout (and an extra request) is noise across 1,000 child runs; MLflow
# also warns about a missing git executable (the image has none; the commit is passed in as a tag).
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
# check_reachable only guards the start. If the server dies mid-run, MLflow's default HTTP retry
# (7 tries, exponential backoff, 120 s timeout) would hang the run for minutes; fail in seconds.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

EXPERIMENT = "curated-vs-random"  # pre-registered experiment name
MODEL_NAME = "next-move"  # pre-registered registered-model name

# The week 4 code that turns the snapshot's frames into labels, subsets and the model. Week 3's
# code_fingerprint (snapshots.CODE_FILES) covers only the dataset code; this one is logged next
# to it. Separate on purpose: adding these files to CODE_FILES would change every snapshot's
# fingerprint and make `verify` report a code change.
TRAINING_CODE_FILES: tuple[str, ...] = (
    "labels.py",
    "selection.py",
    "experiment.py",
    "training_flow.py",
    "tracking.py",
)


def training_code_fingerprint(src_root: Path) -> str:
    """SHA-256 over TRAINING_CODE_FILES (path + content) in sorted order, CRLF normalised to LF
    (the same recipe as snapshots.code_fingerprint)."""
    src_root = Path(src_root)
    digest = hashlib.sha256()
    for name in sorted(TRAINING_CODE_FILES):
        data = (src_root / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0")
        digest.update(f"{len(data)}\0".encode() + data)
    return digest.hexdigest()


class TrackingUnavailable(RuntimeError):
    """The MLflow tracking server cannot be reached."""


def check_reachable(tracking_uri: str, timeout: float = 3.0) -> None:
    """Fail fast, naming the URI, when the tracking store cannot be reached.

    An http(s) URI is probed at /health (so nothing is retried for minutes); any other URI (a
    local database, used by the tests) is opened and queried once.
    """
    try:
        if urlparse(tracking_uri).scheme in ("http", "https"):
            httpx.get(f"{tracking_uri.rstrip('/')}/health", timeout=timeout).raise_for_status()
        else:
            MlflowClient(tracking_uri).search_experiments(max_results=1)
    except Exception as exc:
        raise TrackingUnavailable(
            f"MLflow is not reachable at {tracking_uri} ({type(exc).__name__}: {exc}). "
            "Start it with `docker compose up -d mlflow`."
        ) from exc


def run_url(ui_url: str, experiment_id: str, run_id: str) -> str:
    return f"{ui_url.rstrip('/')}/#/experiments/{experiment_id}/runs/{run_id}"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _experiment_id(client: MlflowClient, name: str, artifact_location: str | None = None) -> str:
    found = client.get_experiment_by_name(name)
    if found is not None:
        return found.experiment_id
    return client.create_experiment(name, artifact_location=artifact_location)


class MlflowLogger:
    """RunLogger that records into MLflow. start() opens the parent run; log_fit() adds a child
    run per fit; finish() writes the summary metrics on the parent and closes it.

    Use as a context manager so an exception ends the parent run FAILED instead of leaving it
    RUNNING; fail(reason) does the same explicitly (a child whose own logging raises ends FAILED).
    """

    def __init__(
        self,
        tracking_uri: str,
        experiment: str = EXPERIMENT,
        artifact_location: str | None = None,  # tests only; the server decides otherwise
    ):
        self.tracking_uri = tracking_uri
        self.client = MlflowClient(tracking_uri)
        self.experiment_id = _experiment_id(self.client, experiment, artifact_location)
        self.parent_run_id: str | None = None
        self._lineage: dict[str, str] = {}  # the parent's tags, copied onto every child run
        self._ended = False

    def __enter__(self) -> "MlflowLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            try:
                self.fail(f"{exc_type.__name__}: {exc}")
            except Exception:  # the server may be the reason we are failing; keep the real error
                pass

    def fail(self, reason: str) -> None:
        """End the parent run FAILED with the reason as a tag. No-op before start() or after
        the run has ended."""
        if self.parent_run_id is None or self._ended:
            return
        self._ended = True
        self.client.set_tag(self.parent_run_id, "failure", reason[:5000])
        self.client.set_terminated(self.parent_run_id, "FAILED")

    def start(self, params: dict, tags: dict) -> None:
        self._lineage = {k: str(v) for k, v in tags.items()}
        run = self.client.create_run(self.experiment_id, tags=self._lineage)
        self.parent_run_id = run.info.run_id
        self.client.log_batch(
            self.parent_run_id,
            params=[Param(k, str(v)) for k, v in params.items()],
        )

    def log_fit(self, result: FitResult) -> None:
        assert self.parent_run_id is not None, "start() before log_fit()"
        child = self.client.create_run(
            self.experiment_id, tags={**self._lineage, MLFLOW_PARENT_RUN_ID: self.parent_run_id}
        )
        run_id = child.info.run_id
        try:
            self._log_child(run_id, result)
        except BaseException:
            try:
                self.client.set_terminated(run_id, "FAILED")
            except Exception:
                pass
            raise
        self.client.set_terminated(run_id, "FINISHED")

    def _log_child(self, run_id: str, result: FitResult) -> None:
        params = {
            "method": result.method,
            "seed": result.seed,
            "fold": result.fold,
            "C": result.C,
            "n_train": result.n_train,
        }
        tags = [RunTag("skipped", result.skipped)] if result.skipped else []
        metrics = []
        if result.skipped is None and result.balanced_accuracy is not None:
            now = _now_ms()
            metrics = [
                Metric("balanced_accuracy", result.balanced_accuracy, now, 0),
                Metric("macro_f1", result.macro_f1, now, 0),
            ]
        self.client.log_batch(
            run_id, params=[Param(k, str(v)) for k, v in params.items()], metrics=metrics, tags=tags
        )

    def finish(self, summary: dict) -> None:
        assert self.parent_run_id is not None, "start() before finish()"
        now = _now_ms()
        metrics = [
            Metric(k, float(v), now, 0) for k, v in summary.items() if isinstance(v, int | float)
        ]
        self.client.log_batch(self.parent_run_id, metrics=metrics)
        self.client.set_terminated(self.parent_run_id, "FINISHED")
        self._ended = True


def register_final_model(
    tracking_uri: str,
    model,
    tags: dict[str, str],
    params: dict | None = None,
    run_id: str | None = None,
    experiment: str = EXPERIMENT,
    artifact_location: str | None = None,  # tests only; the server decides otherwise
    artifacts: dict[str, dict] | None = None,
) -> str:
    """Log the sklearn model under a run and register it as `next-move`; return the version.

    run_id: the parent run to log under (MlflowLogger.parent_run_id); without one a new run is
    opened. tags are set on the registered model version (snapshot_version, dataset_fingerprint,
    label_version, code_fingerprint, selection_method, selection_reason, ...). artifacts: file
    name -> dict, each written as a JSON artifact on the same run (training_frames.json).
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)
    if run_id is None:
        run_id = client.create_run(
            _experiment_id(client, experiment, artifact_location)
        ).info.run_id
    with mlflow.start_run(run_id=run_id):
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        for name, content in (artifacts or {}).items():
            mlflow.log_dict(content, name)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            # explicit: inference would also list torch (imported here, unused by the model)
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", "numpy"],
        )
    version = str(info.registered_model_version)
    for key, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, version, key, str(value))
    return version
