"""train-compare end to end on the fixture data: the Prefect flow, the CLI and MLflow (sqlite).

Fixture: two scenes with 12 front sweeps each, richer CAN (add_training_can) so each fold
trains on two classes, HashEmbedder, a snapshot made the way week 3's tests make one.
"""

import json
import os
from pathlib import Path

import pytest
from mlflow import MlflowClient
from sqlalchemy import text
from typer.testing import CliRunner

from scenario_miner.cli import app as cli_app
from scenario_miner.config import get_settings
from scenario_miner.snapshots import latest_snapshot
from scenario_miner.tracking import EXPERIMENT, MODEL_NAME
from scenario_miner.training_flow import render_report, train_compare
from tests.conftest import REPO_ROOT
from tests.fixtures import SCENE_NAMES, add_front_sweeps, add_maps_and_can, add_training_can
from tests.test_snapshots import make_repo, process, snap

pytestmark = pytest.mark.training

RUN = {"budget": 6, "seeds": 2, "n_folds": 2}


def set_env(monkeypatch, data, mlflow_uri):
    env = {
        "DATABASE_URL": os.environ["TEST_DATABASE_URL"],
        "NUSCENES_ROOT": str(data),
        "NUSCENES_VERSION": "v1.0-mini",
        "EMBEDDER": "hash",
        "REPO_ROOT": str(REPO_ROOT),
        "MLFLOW_TRACKING_URI": mlflow_uri,
        "MLFLOW_UI_URL": "http://localhost:5000",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


@pytest.fixture
def mlflow_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # sqlite stores put run files under ./mlruns
    return f"sqlite:///{tmp_path}/mlflow.db"


@pytest.fixture
def train_env(prefect_harness, engine, dataset_root, tmp_path, monkeypatch, mlflow_uri):
    data = add_maps_and_can(dataset_root)
    add_front_sweeps(data, per_scene=12)
    add_training_can(data)
    repo = make_repo(tmp_path / "repo")
    process(engine, data, set(SCENE_NAMES))
    assert snap(engine, data, repo, "d1") is not None
    set_env(monkeypatch, data, mlflow_uri)
    yield data
    get_settings.cache_clear()


def runs(uri):
    client = MlflowClient(uri)
    exp = client.get_experiment_by_name(EXPERIMENT)
    found = client.search_runs([exp.experiment_id], max_results=1000)
    parents = [r for r in found if "mlflow.parentRunId" not in r.data.tags]
    children = [r for r in found if "mlflow.parentRunId" in r.data.tags]
    return client, parents, children


def test_train_compare_end_to_end_on_fixture(train_env, mlflow_uri, engine):
    result = train_compare(**RUN)

    client, parents, children = runs(mlflow_uri)
    assert len(parents) == 1 and parents[0].info.status == "FINISHED"
    # primary: (random, curated, state-only) x 2 seeds x 2 folds; secondary: ablation
    # (3 methods x 4) and C = 0.1 / 10 (random, curated x 4 each)
    assert len(children) == 12 + 12 + 16
    tags = parents[0].data.tags
    assert tags["snapshot_version"] == "1"
    assert tags["label_version"] == "next-move-v1"
    assert tags["embedder"] and tags["dataset_fingerprint"] and tags["code_fingerprint"]
    assert "git_commit" in tags
    assert parents[0].data.params["budget"] == "6"
    assert parents[0].data.params["model"] == "logistic_regression C=1.0 class_weight=balanced"

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    assert [str(v.version) for v in versions] == ["1"]
    assert versions[0].tags["snapshot_version"] == "1"
    assert result.model_version == "1"
    assert result.final_method == "curated" or result.final_method == "random"

    assert result.primary.n_pairs > 0 and result.primary.skipped == 0

    # lineage: every child carries the parent's snapshot and fingerprint tags
    lineage = ("snapshot_version", "dataset_fingerprint", "code_fingerprint")
    lineage += ("training_code_fingerprint", "label_version")
    assert len(tags["training_code_fingerprint"]) == 64
    for child in children:
        assert {k: child.data.tags[k] for k in lineage} == {k: tags[k] for k in lineage}

    # the final model names its exact training frames, method and seed
    parent = parents[0]
    assert versions[0].run_id == parent.info.run_id
    assert parent.data.params["final_method"] == result.final_method
    assert parent.data.params["final_seed"] == "0"
    path = client.download_artifacts(parent.info.run_id, "training_frames.json", "dl")
    frames = json.loads(Path(path).read_text())
    assert frames["method"] == result.final_method and frames["seed"] == 0
    assert frames["snapshot_version"] == 1
    assert frames["dataset_fingerprint"] == result.dataset_fingerprint
    assert len(frames["tokens"]) == result.final_n_train == len(set(frames["tokens"]))
    assert frames["tokens"] == sorted(frames["tokens"])
    with engine.connect() as conn:
        pool_tokens = set(conn.execute(text("SELECT token FROM training_frames")).scalars())
    assert set(frames["tokens"]) <= pool_tokens
    mv = versions[0].tags
    assert mv["selection_method"] == result.final_method and mv["selection_seed"] == "0"
    assert mv["dataset_fingerprint"] == result.dataset_fingerprint
    assert mv["training_code_fingerprint"] == tags["training_code_fingerprint"]
    assert mv["training_frames_fingerprint"] == frames["training_frames_fingerprint"]
    assert result.n_scenes == 2 and result.n_frames > 0
    assert result.n_inherited + result.n_untagged == result.n_frames


def test_train_compare_rerun_identical_numbers(train_env, mlflow_uri):
    first = train_compare(**RUN)
    second = train_compare(**RUN)

    def numbers(r):
        return [
            (f.method, f.seed, f.fold, f.C, f.n_train, f.balanced_accuracy, f.macro_f1, f.y_pred)
            for f in r.primary.fits + r.ablation.fits
        ] + [f.balanced_accuracy for c in r.sensitivity.values() for f in c.fits]

    assert numbers(first) == numbers(second)
    assert first.primary.diff_ci == second.primary.diff_ci
    assert first.dataset_fingerprint == second.dataset_fingerprint

    def printed(r):
        return [ln for ln in render_report(r, "http://localhost:5000") if "registered" not in ln]

    assert printed(first) == printed(second)
    assert (first.model_version, second.model_version) == ("1", "2")


def test_no_snapshot_gives_clear_error(prefect_harness, engine, mlflow_uri, monkeypatch, tmp_path):
    set_env(monkeypatch, tmp_path, mlflow_uri)
    try:
        with pytest.raises(ValueError, match="run `scenario-miner demo` first"):
            train_compare(**RUN)
    finally:
        get_settings.cache_clear()


def test_cli_prints_the_report(train_env, mlflow_uri):
    result = CliRunner().invoke(
        cli_app, ["train-compare", "--budget", "6", "--seeds", "2", "--folds", "2"]
    )
    assert result.exit_code == 0, result.output
    out = result.output
    for needle in (
        "snapshot v1",
        "labels next-move-v1",
        "budget 6 frames",
        "2 scene folds",
        "2 repeats",
        "state only (no picture)",
        "random",
        "curated",
        "95% interval",
        "secondary: ablation vs curated",
        "secondary: C = 0.1 / 10",
        "same conclusion:",
        "by scenario (pooled",
        "frames with inherited tags:",
        "dropped for missing CAN",
        "MLflow: http://localhost:5000/#/experiments/",
        "model registered: next-move v1",
    ):
        assert needle in out, needle


def test_cli_fails_fast_when_mlflow_unreachable(train_env, monkeypatch, engine):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    get_settings.cache_clear()
    result = CliRunner().invoke(
        cli_app, ["train-compare", "--budget", "6", "--seeds", "2", "--folds", "2"]
    )
    assert result.exit_code == 1
    assert "MLflow is not reachable at http://127.0.0.1:9" in result.output
    with engine.connect() as conn:  # nothing ran: not even the training frames were loaded
        assert conn.execute(text("SELECT count(*) FROM training_frames")).scalar() == 0
    assert latest_snapshot(engine) is not None


def test_cli_without_snapshot_says_what_to_run(
    prefect_harness, engine, mlflow_uri, monkeypatch, tmp_path
):
    set_env(monkeypatch, tmp_path, mlflow_uri)
    result = CliRunner().invoke(cli_app, ["train-compare"])
    assert result.exit_code == 1
    assert "run `scenario-miner demo` first" in result.output
