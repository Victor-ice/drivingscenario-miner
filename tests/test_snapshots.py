import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import text

import scenario_miner
from scenario_miner import near_duplicates, snapshots
from scenario_miner.embedder import HashEmbedder
from scenario_miner.index import index_frames
from scenario_miner.ingest import ingest
from scenario_miner.nuscenes import load_tables
from scenario_miner.snapshots import (
    code_fingerprint,
    create_snapshot,
    export_manifest,
    latest_snapshot,
    read_git_commit,
    snapshot_diff,
    tags_hash,
    verify_snapshot,
)
from scenario_miner.tagging import run_tagging
from tests.fixtures import SCENE_NAMES, add_maps_and_can, make_can_bus

VERSION = "v1.0-mini"
COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
COMMIT_C = "c" * 40
PKG = Path(scenario_miner.__file__).parent
SNAPSHOTS_PY = PKG / "snapshots.py"
DROPS = """
[[drop]]
name = "d1"
scenes = ["scene-0001"]

[[drop]]
name = "d2"
scenes = ["scene-0002"]
"""


def make_repo(root: Path, commit: str = COMMIT_A) -> Path:
    """A stand-in repo: a copy of the package under src/ and a .git with one loose ref."""
    shutil.copytree(
        PKG, root / "src" / "scenario_miner", ignore=shutil.ignore_patterns("__pycache__")
    )
    (root / ".git" / "refs" / "heads").mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / ".git" / "refs" / "heads" / "main").write_text(commit + "\n")
    (root / "drops.toml").write_text(DROPS)
    return root


@pytest.fixture
def repo(tmp_path) -> Path:
    return make_repo(tmp_path / "repo")


@pytest.fixture
def data(dataset_root) -> Path:
    return add_maps_and_can(dataset_root)


def process(engine, data_root: Path, scenes: set[str]) -> None:
    ingest(engine, load_tables(data_root, VERSION), scenes)
    index_frames(engine, HashEmbedder(), data_root)
    run_tagging(engine, data_root, scenes)


def snap(engine, data_root, repo, drop, cutoff=0.95, near_duplicates=None):
    return create_snapshot(
        engine,
        data_root,
        VERSION,
        drop,
        cutoff,
        HashEmbedder().identity,
        repo,
        drops_path=repo / "drops.toml",
        near_duplicates=near_duplicates,
    )


def verify(engine, data_root, repo, version, embedder=None):
    return verify_snapshot(engine, data_root, VERSION, version, embedder or HashEmbedder(), repo)


def members(engine, version: int) -> set[str]:
    with engine.connect() as conn:
        return set(
            conn.execute(
                text("SELECT sample_token FROM snapshot_members WHERE version = :v"), {"v": version}
            ).scalars()
        )


def snapshot_rows(engine, version: int) -> dict[str, list[str]]:
    """Every stored row of one snapshot, as Postgres' text form of the whole row."""
    with engine.connect() as conn:
        return {
            table: sorted(
                conn.execute(
                    text(f"SELECT t::text FROM {table} t WHERE version = :v"), {"v": version}
                ).scalars()
            )
            for table in ("snapshots", "snapshot_members", "snapshot_near_duplicates")
        }


def test_create_snapshot_then_same_drop_returns_none(engine, data, repo):
    assert latest_snapshot(engine) is None
    process(engine, data, set(SCENE_NAMES))
    first = snap(engine, data, repo, "d1")
    assert first is not None and first.version == 1 and first.drop_name == "d1"
    assert first.git_commit == COMMIT_A
    assert snap(engine, data, repo, "d1") is None
    # v1 holds every sample ingested so far, so d2's scene is covered too
    assert snap(engine, data, repo, "d2") is None
    assert latest_snapshot(engine).version == 1
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM snapshots")).scalar() == 1


def test_snapshot_n_contains_all_drops_so_far(engine, data, repo):
    process(engine, data, {"scene-0001"})
    v1 = snap(engine, data, repo, "d1")
    assert members(engine, 1) == {"sample-1-1", "sample-1-2"}
    assert v1.counts["scenes"] == 1 and v1.counts["samples"] == 2
    process(engine, data, {"scene-0002"})
    v2 = snap(engine, data, repo, "d2")
    assert v2.version == 2
    assert members(engine, 2) == {"sample-1-1", "sample-1-2", "sample-2-1", "sample-2-2"}
    assert members(engine, 1) == {"sample-1-1", "sample-1-2"}
    assert v2.counts["scenes"] == 2 and v2.counts["samples"] == 4
    assert latest_snapshot(engine).version == 2


def test_snapshots_have_no_update_path(engine, data, repo):
    # nothing in snapshots.py can change a stored row: no UPDATE/DELETE, no upsert
    tree = ast.parse(SNAPSHOTS_PY.read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sqlalchemy")
        for alias in node.names
    }
    assert not imported & {"update", "delete"}
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    assert not [s for s in strings if isinstance(s, str) and ("UPDATE " in s or "DELETE " in s)]
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "on_conflict_do_update" not in attrs

    # and creating the next snapshot leaves v1's rows byte-identical
    process(engine, data, {"scene-0001"})
    snap(engine, data, repo, "d1", cutoff=-1.0)
    before = snapshot_rows(engine, 1)
    assert all(before.values())
    process(engine, data, {"scene-0002"})
    run_tagging(engine, data)  # retagging everything must not touch v1 either
    assert snap(engine, data, repo, "d2", cutoff=-1.0).version == 2
    assert snapshot_rows(engine, 1) == before


def test_tags_hash_order_independent_and_sensitive_to_detail():
    rows = [
        {"sample_token": "s1", "tag": "night", "source": "rules", "detail": {"b": 1.5, "a": 0.25}},
        {"sample_token": "s1", "tag": "rain", "source": "rules", "detail": None},
        {"sample_token": "s0", "tag": "night", "source": "rules", "detail": {"x": [1, 2.0]}},
    ]
    reordered = [
        rows[2],
        {"tag": "night", "detail": {"a": 0.25, "b": 1.5}, "sample_token": "s1", "source": "rules"},
        rows[1],
    ]
    assert tags_hash(rows) == tags_hash(reordered)
    # floats are compared at 6 decimals, so float noise does not change the hash
    noisy = [dict(rows[0], detail={"b": 1.5 + 1e-9, "a": 0.25}), rows[1], rows[2]]
    assert tags_hash(noisy) == tags_hash(rows)
    changed = [dict(rows[0], detail={"b": 1.5, "a": 0.26}), rows[1], rows[2]]
    assert tags_hash(changed) != tags_hash(rows)
    assert tags_hash(rows[:2]) != tags_hash(rows)


def _copy_package(dst: Path) -> Path:
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def test_code_fingerprint_crlf_equals_lf(tmp_path):
    lf = _copy_package(tmp_path / "lf")
    crlf = _copy_package(tmp_path / "crlf")
    for path in lf.rglob("*.py"):  # the checkout itself may be either
        lf_bytes = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(lf_bytes)
        (crlf / path.relative_to(lf)).write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
    assert (crlf / "tagging.py").read_bytes() != (lf / "tagging.py").read_bytes()
    assert code_fingerprint(crlf) == code_fingerprint(lf)


def test_code_fingerprint_changes_when_a_code_file_changes(tmp_path):
    src = _copy_package(tmp_path / "pkg")
    before = code_fingerprint(src)
    with (src / "api.py").open("a") as f:  # not a result-affecting file
        f.write("\n# docs only\n")
    assert code_fingerprint(src) == before
    with (src / "tags" / "rules.py").open("a") as f:
        f.write("\n# a change to the rules\n")
    assert code_fingerprint(src) != before


def test_read_git_commit_from_loose_and_packed_refs(tmp_path):
    repo = make_repo(tmp_path / "repo")
    git = repo / ".git"
    assert read_git_commit(repo) == COMMIT_A
    (git / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        f"{COMMIT_C} refs/heads/other\n"
        f"{COMMIT_B} refs/heads/main\n"
        f"^{COMMIT_C}\n"
    )
    assert read_git_commit(repo) == COMMIT_A  # a loose ref wins over packed-refs
    (git / "refs" / "heads" / "main").unlink()
    assert read_git_commit(repo) == COMMIT_B
    (git / "HEAD").write_text(COMMIT_C + "\n")  # detached HEAD
    assert read_git_commit(repo) == COMMIT_C
    (git / "HEAD").write_text("ref: refs/heads/missing\n")
    assert read_git_commit(repo) == "unknown"
    assert read_git_commit(tmp_path / "not-a-repo") == "unknown"


def test_verify_passes_on_untouched_snapshot(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    with engine.connect() as conn:
        n_tags = conn.execute(text("SELECT count(*) FROM tags WHERE source = 'rules'")).scalar()
    assert n_tags > 0
    result = verify(engine, data, repo, 1)
    assert result.ok, result.lines
    assert f"tags rebuilt: {n_tags}/{n_tags} identical" in result.lines
    assert "embeddings checked: 8/8 within tolerance (cosine >= 0.999)" in result.lines


def test_verify_fails_when_tags_changed(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    with engine.begin() as conn:
        # stored results that the code and inputs did not produce
        conn.execute(
            text(
                "UPDATE tags SET detail = '{\"tampered\": true}' WHERE (sample_token, tag) = "
                "(SELECT sample_token, tag FROM tags ORDER BY 1, 2 LIMIT 1)"
            )
        )
        n_tags = conn.execute(text("SELECT count(*) FROM tags")).scalar()
    snap(engine, data, repo, "d1")
    result = verify(engine, data, repo, 1)
    assert not result.ok
    tag_lines = [line for line in result.lines if line.startswith("tags rebuilt:")]
    assert tag_lines == [f"tags rebuilt: {n_tags - 1}/{n_tags} identical - MISMATCH with v1"]


def test_verify_fails_when_input_file_changed(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    make_can_bus(data, "scene-0001", 1_532_402_927_000_000, 5.0, speed_mps=3.0, decel_at=None)
    result = verify(engine, data, repo, 1)
    assert not result.ok
    assert "inputs changed: can_bus" in result.lines


def test_verify_fails_when_a_non_front_camera_image_changed(engine, data, repo):
    # embeddings and near-duplicate marks read all cameras, so every camera is fingerprinted
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    with engine.connect() as conn:
        back = conn.execute(
            text("SELECT filename FROM frames WHERE channel = 'CAM_BACK' ORDER BY token LIMIT 1")
        ).scalar()
    Image.new("RGB", (16, 16), (1, 2, 3)).save(data / back, "JPEG")
    result = verify(engine, data, repo, 1)
    assert not result.ok
    assert "inputs changed: images" in result.lines, result.lines


def test_verify_fails_on_code_fingerprint_change(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    with (repo / "src" / "scenario_miner" / "tagging.py").open("a") as f:
        f.write("\n# changed after the snapshot\n")
    result = verify(engine, data, repo, 1)
    assert not result.ok
    assert any(line.startswith("code changed since v1") for line in result.lines)
    assert not any(line.startswith("tags rebuilt") for line in result.lines)


def test_verify_reports_but_accepts_different_git_commit(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    (repo / ".git" / "refs" / "heads" / "main").write_text(COMMIT_B + "\n")
    result = verify(engine, data, repo, 1)
    assert result.ok, result.lines
    git_lines = [line for line in result.lines if line.startswith("git commit")]
    assert git_lines == [
        f"git commit: snapshot {COMMIT_A[:12]}, now {COMMIT_B[:12]} (informational, not a failure)"
    ]


def test_verify_uses_stored_cutoff_not_current_constant(engine, data, repo, monkeypatch):
    process(engine, data, set(SCENE_NAMES))
    # -1.0 marks every frame after the first of each scene+camera: 2 scenes x 2 cameras
    v1 = snap(engine, data, repo, "d1", cutoff=-1.0)
    assert v1.counts["near_duplicates"] == 4
    monkeypatch.setattr(near_duplicates, "NEAR_DUP_CUTOFF", 0.95)
    result = verify(engine, data, repo, 1)
    assert result.ok, result.lines
    assert "near-duplicates re-marked: 4/4 identical (cut-off -1)" in result.lines


def test_verify_fails_when_a_stored_embedding_disagrees(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    other = np.zeros(512)
    other[0] = 1.0  # a unit vector unrelated to the hash embedding of any image
    with engine.begin() as conn:
        token = conn.execute(text("SELECT min(token) FROM frames")).scalar()
        conn.execute(
            text("UPDATE frames SET embedding = CAST(:v AS vector) WHERE token = :t"),
            {"v": str(other.tolist()), "t": token},
        )
    result = verify(engine, data, repo, 1)
    assert not result.ok
    assert "embeddings checked: 7/8 within tolerance (cosine >= 0.999)" in result.lines
    bad = [line for line in result.lines if line.startswith("embeddings outside tolerance:")]
    assert len(bad) == 1 and token in bad[0]
    assert result.lines[-1] == "verify v1: FAILED"


def test_verify_fails_on_rules_version_change(engine, data, repo, monkeypatch):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    monkeypatch.setattr(snapshots, "RULES_VERSION", "rules-v99")
    result = verify(engine, data, repo, 1)
    assert not result.ok
    assert any(line.startswith("rules version changed since v1") for line in result.lines)
    assert not any(line.startswith("tags rebuilt") for line in result.lines)


def test_verify_fails_on_embedder_identity_change(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")

    class Renamed(HashEmbedder):  # same vectors, different model name
        def __init__(self):
            super().__init__()
            self.identity = "other-model"

    result = verify(engine, data, repo, 1, embedder=Renamed())
    assert not result.ok
    assert f"embedder differs: snapshot {HashEmbedder().identity}, given other-model" in (
        result.lines
    )
    assert not any(line.startswith("embeddings checked") for line in result.lines)


def test_verify_bypasses_embedding_cache(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    snap(engine, data, repo, "d1")
    poison = np.zeros(512)
    poison[0] = 1.0
    with engine.begin() as conn:
        n = conn.execute(
            text("UPDATE embedding_cache SET embedding = CAST(:v AS vector)"),
            {"v": str(poison.tolist())},
        ).rowcount
    assert n == 8

    class Counting(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.paths: list[Path] = []

        def embed_images(self, paths):
            self.paths.extend(paths)
            return super().embed_images(paths)

    counting = Counting()
    result = verify(engine, data, repo, 1, embedder=counting)
    assert result.ok, result.lines
    assert len(counting.paths) == 8  # every checked frame was really re-embedded


def test_snapshot_diff_counts(engine, data, repo, tmp_path):
    def tag_counts(scene: str) -> dict[str, int]:
        with engine.connect() as conn:
            return dict(
                conn.execute(
                    text(
                        "SELECT t.tag, count(*) FROM tags t JOIN samples s ON s.token = "
                        "t.sample_token JOIN scenes c ON c.token = s.scene_token "
                        "WHERE c.name = :n GROUP BY t.tag"
                    ),
                    {"n": scene},
                ).all()
            )

    process(engine, data, {"scene-0001"})
    snap(engine, data, repo, "d1", cutoff=-1.0)
    process(engine, data, {"scene-0002"})
    snap(engine, data, repo, "d2", cutoff=-1.0)
    first = snapshot_diff(engine, 1)
    assert first["new_scenes"] == 1 and first["new_frames"] == 4
    assert first["near_duplicates_marked"] == 2
    assert first["tag_deltas"] == tag_counts("scene-0001")
    second = snapshot_diff(engine, 2)
    assert second["new_scenes"] == 1 and second["new_frames"] == 4
    assert second["near_duplicates_marked"] == 2
    assert second["tag_deltas"] == tag_counts("scene-0002")
    assert second["tag_deltas"]  # the moving, braking scene has tags

    path = export_manifest(engine, 2, tmp_path / "out")
    assert path == tmp_path / "out" / "v2.json"
    manifest = json.loads(path.read_text())
    assert manifest["version"] == 2 and manifest["drop_name"] == "d2"
    assert manifest["members"] == ["sample-1-1", "sample-1-2", "sample-2-1", "sample-2-2"]
    assert len(manifest["near_duplicates"]) == 4


def test_create_snapshot_stores_given_near_duplicates(engine, data, repo):
    process(engine, data, set(SCENE_NAMES))
    given = {"sd-sample-1-2-CAM_FRONT"}
    v1 = snap(engine, data, repo, "d1", cutoff=0.95, near_duplicates=given)
    assert v1.counts["near_duplicates"] == 1
    with engine.connect() as conn:
        stored = set(
            conn.execute(text("SELECT frame_token FROM snapshot_near_duplicates")).scalars()
        )
    assert stored == given
