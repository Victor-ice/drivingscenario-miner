import os
from pathlib import Path

import pytest

from scenario_miner.db import Base, init_db, make_engine
from tests.fixtures import make_dataset


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return make_dataset(tmp_path / "nuscenes")


@pytest.fixture(scope="session")
def _engine():
    url = os.environ["TEST_DATABASE_URL"]
    eng = make_engine(url)
    yield eng
    eng.dispose()


@pytest.fixture
def engine(_engine):
    Base.metadata.drop_all(_engine)
    init_db(_engine)
    yield _engine
    _engine.dispose()
