"""SQLAlchemy models and schema setup for PostgreSQL + pgvector."""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    DateTime,
    Engine,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIM = 512


class Base(DeclarativeBase):
    pass


class Scene(Base):
    __tablename__ = "scenes"

    token: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    description: Mapped[str] = mapped_column(Text)
    location: Mapped[str] = mapped_column(String)
    n_samples: Mapped[int] = mapped_column(Integer)


class Sample(Base):
    __tablename__ = "samples"

    token: Mapped[str] = mapped_column(String, primary_key=True)
    scene_token: Mapped[str] = mapped_column(ForeignKey("scenes.token"), index=True)
    timestamp: Mapped[int] = mapped_column(BigInteger)
    ego_x: Mapped[float] = mapped_column()
    ego_y: Mapped[float] = mapped_column()
    ego_z: Mapped[float] = mapped_column()
    ego_yaw: Mapped[float | None] = mapped_column(nullable=True)


class Frame(Base):
    __tablename__ = "frames"
    __table_args__ = (Index("ix_frames_channel", "channel"),)

    token: Mapped[str] = mapped_column(String, primary_key=True)
    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), index=True)
    channel: Mapped[str] = mapped_column(String)
    filename: Mapped[str] = mapped_column(String)
    timestamp: Mapped[int] = mapped_column(BigInteger)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)


class Annotation(Base):
    __tablename__ = "annotations"

    token: Mapped[str] = mapped_column(String, primary_key=True)
    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), index=True)
    category: Mapped[str] = mapped_column(String)
    category_group: Mapped[str] = mapped_column(String)
    instance_token: Mapped[str | None] = mapped_column(String, nullable=True)
    x: Mapped[float | None] = mapped_column(nullable=True)
    y: Mapped[float | None] = mapped_column(nullable=True)
    z: Mapped[float | None] = mapped_column(nullable=True)
    length: Mapped[float | None] = mapped_column(nullable=True)
    width: Mapped[float | None] = mapped_column(nullable=True)
    height: Mapped[float | None] = mapped_column(nullable=True)
    yaw: Mapped[float | None] = mapped_column(nullable=True)
    attributes: Mapped[list[str] | None] = mapped_column(ARRAY(String), nullable=True)
    visibility: Mapped[str | None] = mapped_column(String, nullable=True)
    num_lidar_pts: Mapped[int | None] = mapped_column(Integer, nullable=True)


class EgoStateRow(Base):
    __tablename__ = "ego_states"

    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), primary_key=True)
    has_can: Mapped[bool] = mapped_column(Boolean)
    speed_mps: Mapped[float | None] = mapped_column(nullable=True)
    long_accel_min: Mapped[float | None] = mapped_column(nullable=True)
    yaw_rate: Mapped[float | None] = mapped_column(nullable=True)
    brake_pressed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    left_signal: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    right_signal: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class Tag(Base):
    __tablename__ = "tags"
    __table_args__ = (Index("ix_tags_tag", "tag"),)

    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), primary_key=True)
    tag: Mapped[str] = mapped_column(String, primary_key=True)
    source: Mapped[str] = mapped_column(String, primary_key=True)
    version: Mapped[str] = mapped_column(String)
    detail: Mapped[dict | None] = mapped_column(JSONB, nullable=True)


class FrameSimilarity(Base):
    """Cosine similarity of a frame's CLIP embedding to the previous keyframe's (same camera)."""

    __tablename__ = "frame_similarity"

    frame_token: Mapped[str] = mapped_column(ForeignKey("frames.token"), primary_key=True)
    prev_frame_token: Mapped[str] = mapped_column(ForeignKey("frames.token"))
    cosine: Mapped[float] = mapped_column()


class ProcessedStep(Base):
    """A pipeline step finished for a scene at a given version (drives incremental runs)."""

    __tablename__ = "processed_steps"

    scene_name: Mapped[str] = mapped_column(String, primary_key=True)
    step: Mapped[str] = mapped_column(String, primary_key=True)
    version: Mapped[str] = mapped_column(String, primary_key=True)
    done_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EmbeddingCache(Base):
    """Image embedding keyed by SHA-256 of the image bytes and the embedder identity."""

    __tablename__ = "embedding_cache"

    content_hash: Mapped[str] = mapped_column(String, primary_key=True)
    embedder: Mapped[str] = mapped_column(String, primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))


class Snapshot(Base):
    """An immutable, numbered dataset version: inserted once, never updated."""

    __tablename__ = "snapshots"

    version: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    drop_name: Mapped[str] = mapped_column(String)
    git_commit: Mapped[str] = mapped_column(String)
    code_fingerprint: Mapped[str] = mapped_column(String)
    rules_version: Mapped[str] = mapped_column(String)
    embedder: Mapped[str] = mapped_column(String)
    near_dup_cutoff: Mapped[float] = mapped_column()
    input_fingerprints: Mapped[dict] = mapped_column(JSONB)
    tags_hash: Mapped[str] = mapped_column(String)
    counts: Mapped[dict] = mapped_column(JSONB)


class SnapshotMember(Base):
    __tablename__ = "snapshot_members"

    version: Mapped[int] = mapped_column(ForeignKey("snapshots.version"), primary_key=True)
    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), primary_key=True)


class SnapshotNearDuplicate(Base):
    """A frame marked (never removed) as a near-duplicate in a snapshot."""

    __tablename__ = "snapshot_near_duplicates"

    version: Mapped[int] = mapped_column(ForeignKey("snapshots.version"), primary_key=True)
    frame_token: Mapped[str] = mapped_column(ForeignKey("frames.token"), primary_key=True)


class TrainingFrame(Base):
    """A front-camera frame (keyframe or sweep) used to train the next-move model.

    Kept apart from `frames` so search, coverage, snapshots and week 1-3 counts never see sweeps.
    """

    __tablename__ = "training_frames"

    token: Mapped[str] = mapped_column(String, primary_key=True)  # sample_data token
    scene_name: Mapped[str] = mapped_column(String, index=True)
    timestamp: Mapped[int] = mapped_column(BigInteger)  # microseconds
    filename: Mapped[str] = mapped_column(String)
    is_key_frame: Mapped[bool] = mapped_column(Boolean)
    nearest_sample_token: Mapped[str] = mapped_column(String)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    label: Mapped[str | None] = mapped_column(String, nullable=True)
    label_version: Mapped[str | None] = mapped_column(String, nullable=True)
    speed_mps: Mapped[float | None] = mapped_column(nullable=True)
    yaw_rate: Mapped[float | None] = mapped_column(nullable=True)


class VlmAnswer(Base):
    """Every VLM answer per (picture, version): different prompt or model versions coexist."""

    __tablename__ = "vlm_answers"

    sample_token: Mapped[str] = mapped_column(ForeignKey("samples.token"), primary_key=True)
    version: Mapped[str] = mapped_column(String, primary_key=True)
    raw: Mapped[str] = mapped_column(Text)
    answers: Mapped[dict | None] = mapped_column(JSONB, nullable=True)  # tag -> bool when ok
    ok: Mapped[bool] = mapped_column(Boolean)


# Columns added after week 1: create_all never alters existing tables, so init_db adds them.
ADDED_COLUMNS: list[tuple[str, str, str]] = [
    ("samples", "ego_yaw", "DOUBLE PRECISION"),
    ("annotations", "instance_token", "VARCHAR"),
    ("annotations", "x", "DOUBLE PRECISION"),
    ("annotations", "y", "DOUBLE PRECISION"),
    ("annotations", "z", "DOUBLE PRECISION"),
    ("annotations", "length", "DOUBLE PRECISION"),
    ("annotations", "width", "DOUBLE PRECISION"),
    ("annotations", "height", "DOUBLE PRECISION"),
    ("annotations", "yaw", "DOUBLE PRECISION"),
    ("annotations", "attributes", "VARCHAR[]"),
    ("annotations", "visibility", "VARCHAR"),
    ("annotations", "num_lidar_pts", "INTEGER"),
]


def make_engine(url: str) -> Engine:
    return create_engine(url)


def init_db(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        for table, column, sql_type in ADDED_COLUMNS:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {sql_type}"))
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS frames_embedding_hnsw "
                "ON frames USING hnsw (embedding vector_cosine_ops)"
            )
        )
