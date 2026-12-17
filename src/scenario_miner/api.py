"""FastAPI app: text search over indexed driving frames."""

import logging
import threading
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from scenario_miner.config import get_settings
from scenario_miner.coverage import coverage_report, tag_counts
from scenario_miner.db import Annotation, Frame, Sample, Scene, init_db, make_engine
from scenario_miner.embedder import Embedder, get_embedder
from scenario_miner.search import SearchHit, browse_frames, search_frames

logger = logging.getLogger(__name__)

Channel = Literal[
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def create_app(
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    data_root: Path | None = None,
) -> FastAPI:
    """Build the app. Anything left None comes from settings, lazily and once.

    `data_root` is the nuScenes root images are served from (default settings.nuscenes_root);
    tests point it at the synthetic dataset.
    """
    app = FastAPI(title="Driving Scenario Miner")
    state: dict = {"engine": engine, "embedder": embedder, "data_root": data_root}

    # Sync endpoints run in a threadpool: guard lazy init so each is built exactly once.
    lock = threading.Lock()

    def get_engine() -> Engine:
        if state["engine"] is None:
            with lock:
                if state["engine"] is None:
                    # Our own engine: make sure the schema exists (idempotent), so /search
                    # and /stats work before the first `ingest`. Injected engines are left alone.
                    new_engine = make_engine(get_settings().database_url)
                    init_db(new_engine)
                    state["engine"] = new_engine
        return state["engine"]

    def get_emb() -> Embedder:
        if state["embedder"] is None:
            with lock:
                if state["embedder"] is None:
                    state["embedder"] = get_embedder(get_settings().embedder)
        return state["embedder"]

    def get_root() -> Path:
        return state["data_root"] or get_settings().nuscenes_root

    @app.get("/health")
    def health():
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            logger.warning("health check failed", exc_info=True)
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return {"status": "ok"}

    @app.get("/search")
    def search(
        q: Annotated[str, Query()],
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        channel: Channel | None = None,
        tags: Annotated[list[str], Query()] = [],  # noqa: B006 - FastAPI copies the default
        hide_near_duplicates: bool = False,
    ) -> list[SearchHit]:
        q = q.strip()
        if not q:
            raise HTTPException(status_code=422, detail="q must not be blank")
        return search_frames(
            get_engine(), get_emb().embed_text(q), limit, channel, tags, hide_near_duplicates
        )

    @app.get("/scenarios")
    def scenarios(
        tags: Annotated[list[str], Query(min_length=1)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        channel: Channel | None = None,
        hide_near_duplicates: bool = False,
    ) -> list[SearchHit]:
        return browse_frames(get_engine(), tags, limit, channel, hide_near_duplicates)

    @app.get("/tags")
    def tags_endpoint() -> list[dict]:
        return tag_counts(get_engine())

    @app.get("/coverage")
    def coverage() -> dict:
        return coverage_report(get_engine())

    @app.get("/frames/{token}/image")
    def frame_image(token: str) -> FileResponse:
        with Session(get_engine()) as session:
            filename = session.scalars(select(Frame.filename).where(Frame.token == token)).first()
        if filename is None:
            raise HTTPException(status_code=404, detail="unknown frame")
        path = get_root() / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="image file missing")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/stats")
    def stats() -> dict[str, int]:
        with Session(get_engine()) as s:
            return {
                "scenes": s.scalar(select(func.count()).select_from(Scene)),
                "samples": s.scalar(select(func.count()).select_from(Sample)),
                "frames": s.scalar(select(func.count()).select_from(Frame)),
                "annotations": s.scalar(select(func.count()).select_from(Annotation)),
                "frames_indexed": s.scalar(
                    select(func.count()).select_from(Frame).where(Frame.embedding.is_not(None))
                ),
            }

    return app


def app_factory() -> FastAPI:
    """uvicorn factory entry point (`scenario_miner.api:app_factory`)."""
    return create_app()
