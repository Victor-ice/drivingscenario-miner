from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://miner:miner@localhost:5432/scenario_miner"
    nuscenes_root: Path = Path("/app/data/nuscenes")
    nuscenes_version: str = "v1.0-mini"
    embedder: Literal["clip", "hash"] = "clip"

    # --- pipeline (Prefect flow process_drop) ---
    # The pipeline's own database route (through toxiproxy in Compose); None = database_url.
    pipeline_database_url: str | None = None
    alert_webhook_url: str = "http://alert-inbox:8600/alert"
    prefect_ui_url: str = "http://localhost:4200"
    retry_delays: list[float] = [5, 10, 20]  # seconds before retry 1, 2, 3
    toxiproxy_url: str = "http://toxiproxy:8474"
    drops_file: Path = Path("/app/drops.toml")
    repo_root: Path = Path("/app")
    outage_seconds: float = 12.0  # length of the injected `short` outage

    # --- week 4: MLflow (experiment tracking + model registry) ---
    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_ui_url: str = "http://localhost:5000"  # links printed for the host's browser

    # --- week 4: the local vision-language model (`vlm` service) ---
    # Pinned by name and exact Hub commit, so a rerun loads the same weights.
    vlm_model: str = "Qwen/Qwen3.5-0.8B"
    vlm_revision: str = "2fc06364715b967f1860aea9cf38778875588b17"

    @property
    def pipeline_db_url(self) -> str:
        return self.pipeline_database_url or self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
