"""Nearest-neighbour search over frame embeddings."""

import numpy as np
from pydantic import BaseModel
from sqlalchemy import Engine, text

# Per-sample object counts by category group, joined onto each hit in the same statement.
_SQL = text(
    """
    SELECT f.token AS frame_token,
           s.name AS scene_name,
           s.description AS scene_description,
           f.channel AS channel,
           f.timestamp AS timestamp,
           1 - (f.embedding <=> CAST(:q AS vector)) AS score,
           COALESCE(c.counts, CAST('{}' AS json)) AS object_counts
    FROM frames f
    JOIN samples sa ON sa.token = f.sample_token
    JOIN scenes s ON s.token = sa.scene_token
    LEFT JOIN (
        SELECT sample_token, json_object_agg(category_group, n) AS counts
        FROM (
            SELECT sample_token, category_group, count(*) AS n
            FROM annotations
            GROUP BY sample_token, category_group
        ) g
        GROUP BY sample_token
    ) c ON c.sample_token = f.sample_token
    WHERE f.embedding IS NOT NULL
      AND (CAST(:channel AS text) IS NULL OR f.channel = CAST(:channel AS text))
    ORDER BY f.embedding <=> CAST(:q AS vector)
    LIMIT :limit
    """
)


class SearchHit(BaseModel):
    frame_token: str
    scene_name: str
    scene_description: str
    channel: str
    timestamp: int
    score: float
    image_url: str
    object_counts: dict[str, int]


def search_frames(
    engine: Engine, query_vec: np.ndarray, limit: int, channel: str | None = None
) -> list[SearchHit]:
    """Top-`limit` frames by cosine similarity, optionally restricted to one camera channel."""
    q = "[" + ",".join(f"{float(x):.8f}" for x in query_vec) + "]"
    with engine.begin() as conn:
        # Keep scanning the HNSW index until enough rows pass the channel filter.
        conn.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        rows = conn.execute(_SQL, {"q": q, "limit": limit, "channel": channel}).mappings().all()
    return [
        SearchHit(**row, image_url=f"/frames/{row['frame_token']}/image") for row in rows
    ]
