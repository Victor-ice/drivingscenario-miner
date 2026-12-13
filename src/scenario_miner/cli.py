"""`scenario-miner` command line."""

import logging
from typing import Annotated

import typer

from scenario_miner.config import get_settings
from scenario_miner.db import init_db, make_engine

app = typer.Typer(help="Driving scenario miner", no_args_is_help=True)


@app.callback()
def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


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
