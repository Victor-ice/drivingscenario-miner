from pathlib import Path

import pytest

from tests.fixtures import make_dataset


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return make_dataset(tmp_path / "nuscenes")
