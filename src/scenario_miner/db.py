"""SQLAlchemy models and schema setup for PostgreSQL + pgvector."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Engine,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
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


def make_engine(url: str) -> Engine:
    return create_engine(url)


def init_db(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS frames_embedding_hnsw "
                "ON frames USING hnsw (embedding vector_cosine_ops)"
            )
        )
