import json
import time
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from scenario_miner.experiment import FitResult
from scenario_miner.snapshots import CODE_FILES
from scenario_miner.tracking import (
    MODEL_NAME,
    TRAINING_CODE_FILES,
    MlflowLogger,
    TrackingUnavailable,
    check_reachable,
    register_final_model,
    run_url,
    training_code_fingerprint,
)

PARAMS = {"budget": 400, "n_folds": 5, "seeds": "0-19", "cutoff": 0.9, "model": "logreg"}
TAGS = {
    "snapshot_version": "3",
    "dataset_fingerprint": "abc",
    "label_version": "next-move-v1",
    "code_fingerprint": "def",
    "git_commit": "123",
    "embedder": "clip",
}


def fit(method="curated", seed=0, fold=0, skipped=None, ba=0.7):
    ok = skipped is None
    return FitResult(
        method=method,
        seed=seed,
        fold=fold,
        n_train=40,
        C=1.0,
        balanced_accuracy=ba if ok else None,
        macro_f1=0.6 if ok else None,
        skipped=skipped,
        y_true=["stop"] if ok else [],
        y_pred=["stop"] if ok else [],
        test_tags=[frozenset()] if ok else [],
    )


@pytest.fixture
def uri(tmp_path):
    return f"sqlite:///{tmp_path}/mlflow.db"


def children(uri, logger):
    client = MlflowClient(uri)
    runs = client.search_runs([logger.experiment_id], max_results=100)
    parent = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    kids = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
    return parent, kids


def test_child_run_per_fit_with_params_and_metrics(uri, tmp_path):
    logger = MlflowLogger(uri, artifact_location=str(tmp_path / "art"))
    logger.start(PARAMS, TAGS)
    for seed in range(3):
        logger.log_fit(fit(seed=seed, fold=seed, ba=0.5 + seed / 10))
    logger.finish({"diff_mean": 0.02, "skipped": 0})
    parent, kids = children(uri, logger)
    assert len(parent) == 1 and len(kids) == 3
    assert parent[0].data.tags["snapshot_version"] == "3"
    assert parent[0].data.params["budget"] == "400"
    assert parent[0].data.metrics["diff_mean"] == 0.02
    assert parent[0].info.status == "FINISHED"
    assert {k.data.tags["mlflow.parentRunId"] for k in kids} == {parent[0].info.run_id}
    for kid in kids:  # every fit carries the parent's lineage tags (snapshot, fingerprints, ...)
        assert {k: kid.data.tags.get(k) for k in TAGS} == TAGS
    kid = next(k for k in kids if k.data.params["seed"] == "2")
    assert kid.data.params == {
        "method": "curated",
        "seed": "2",
        "fold": "2",
        "C": "1.0",
        "n_train": "40",
    }
    assert kid.data.metrics["balanced_accuracy"] == pytest.approx(0.7)
    assert kid.data.metrics["macro_f1"] == pytest.approx(0.6)
    assert MlflowClient(uri).list_artifacts(kid.info.run_id) == []


def test_skipped_fit_has_reason_and_no_metrics(uri, tmp_path):
    logger = MlflowLogger(uri, artifact_location=str(tmp_path / "art"))
    logger.start(PARAMS, TAGS)
    logger.log_fit(fit(skipped="one class in training subset"))
    logger.finish({})
    _, kids = children(uri, logger)
    assert kids[0].data.tags["skipped"] == "one class in training subset"
    assert kids[0].data.metrics == {}
    assert kids[0].data.params["method"] == "curated"


def test_register_final_model_tags(uri, tmp_path):
    model = DummyClassifier().fit([[0.0], [1.0]], ["a", "b"])
    tags = {
        **TAGS,
        "selection_method": "curated",
        "selection_reason": "no measurable difference",
    }
    version = register_final_model(
        uri,
        model,
        tags,
        params={"n_train": 40},
        artifact_location=str(tmp_path / "art"),
    )
    assert version == "1"
    client = MlflowClient(uri)
    mv = client.get_model_version(MODEL_NAME, "1")
    assert mv.tags["snapshot_version"] == "3"
    assert mv.tags["selection_method"] == "curated"
    assert mv.tags["selection_reason"] == "no measurable difference"
    assert set(tags) <= set(mv.tags)
    run = client.get_run(mv.run_id)
    assert run.data.params["n_train"] == "40"
    assert "mlflow.parentRunId" not in run.data.tags
    loaded = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/1")
    assert list(loaded.predict([[0.0]])) == ["a"]


def test_register_final_model_logs_artifacts(uri, tmp_path):
    model = DummyClassifier().fit([[0.0], [1.0]], ["a", "b"])
    frames = {"method": "random", "seed": 0, "tokens": ["t1", "t2"]}
    version = register_final_model(
        uri,
        model,
        TAGS,
        params={"final_method": "random", "final_seed": 0},
        artifacts={"training_frames.json": frames},
        artifact_location=str(tmp_path / "art"),
    )
    client = MlflowClient(uri)
    run_id = client.get_model_version(MODEL_NAME, version).run_id
    assert "training_frames.json" in {a.path for a in client.list_artifacts(run_id)}
    path = client.download_artifacts(run_id, "training_frames.json", str(tmp_path / "dl"))
    assert json.loads(Path(path).read_text()) == frames
    assert client.get_run(run_id).data.params["final_seed"] == "0"


def test_training_code_fingerprint_covers_week4_training_code(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in TRAINING_CODE_FILES:
        (src / name).write_text(f"# {name}\n")
    (src / "cli.py").write_text("# not training code\n")
    before = training_code_fingerprint(src)
    assert len(before) == 64
    (src / "cli.py").write_text("# changed\n")
    assert training_code_fingerprint(src) == before  # only the training files count
    (src / "experiment.py").write_bytes(b"# experiment.py\r\n")
    assert training_code_fingerprint(src) == before  # CRLF and LF hash the same
    (src / "experiment.py").write_text("# experiment.py changed\n")
    assert training_code_fingerprint(src) != before
    assert set(TRAINING_CODE_FILES) == {
        "labels.py",
        "selection.py",
        "experiment.py",
        "training_flow.py",
        "tracking.py",
    }
    assert not set(TRAINING_CODE_FILES) & set(CODE_FILES)  # week 3 snapshots stay unaffected


def test_check_reachable_fails_fast(uri):
    start = time.monotonic()
    with pytest.raises(TrackingUnavailable, match="127.0.0.1:9"):
        check_reachable("http://127.0.0.1:9")
    assert time.monotonic() - start < 10
    check_reachable(uri)  # a local database is reachable


def test_run_url():
    assert (
        run_url("http://localhost:5000/", "1", "abc")
        == "http://localhost:5000/#/experiments/1/runs/abc"
    )


def test_exception_ends_runs_failed(uri, tmp_path):
    loc = str(tmp_path / "art")
    with pytest.raises(RuntimeError, match="boom"):
        with MlflowLogger(uri, artifact_location=loc) as logger:
            logger.start(PARAMS, TAGS)
            logger.log_fit(fit())
            raise RuntimeError("boom")
    parent, kids = children(uri, logger)
    assert parent[0].info.status == "FAILED"
    assert "boom" in parent[0].data.tags["failure"]
    assert kids[0].info.status == "FINISHED"
    logger.fail("again")  # already ended: no-op

    # a finished run stays FINISHED even if the block later raises
    with pytest.raises(RuntimeError):
        with MlflowLogger(uri, artifact_location=loc) as ok:
            ok.start(PARAMS, TAGS)
            ok.finish({})
            raise RuntimeError("late")
    assert MlflowClient(uri).get_run(ok.parent_run_id).info.status == "FINISHED"


def test_child_ends_failed_when_its_logging_raises(uri, tmp_path, monkeypatch):
    logger = MlflowLogger(uri, artifact_location=str(tmp_path / "art"))
    logger.start(PARAMS, TAGS)

    def broken(*args, **kwargs):
        raise OSError("server went away")

    monkeypatch.setattr(logger.client, "log_batch", broken)
    with pytest.raises(OSError):
        logger.log_fit(fit())
    monkeypatch.undo()
    _, kids = children(uri, logger)
    assert [k.info.status for k in kids] == ["FAILED"]


def test_http_retries_are_bounded():
    import os

    assert int(os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"]) <= 2
    assert int(os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"]) <= 10
