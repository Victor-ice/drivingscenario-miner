from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://miner:miner@localhost:5432/scenario_miner"
    nuscenes_root: Path = Path("/app/data/nuscenes")
    nuscenes_version: str = "v1.0-mini"
    embedder: Literal["clip", "hash"] = "clip"


@lru_cache
def get_settings() -> Settings:
    return Settings()
