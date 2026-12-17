"""Nearest-neighbour search over frame embeddings."""

import numpy as np
from pydantic import BaseModel
from sqlalchemy import Engine, text

# Shared pieces: per-sample object counts and rule tags are joined onto each hit in the same
# statement; the tag filter keeps only samples that carry ALL the requested rule tags.
# `hide` skips frames marked (not removed) as near-duplicates in the latest snapshot; with no
# snapshot nothing matches, so it is a no-op. It sits in the same WHERE as the other filters so
# the HNSW iterative scan keeps going until `limit` rows pass.
_SELECT = """
    SELECT f.token AS frame_token,
           s.name AS scene_name,
           s.description AS scene_description,
           f.channel AS channel,
           f.timestamp AS timestamp,
           {score} AS score,
           COALESCE(c.counts, CAST('{{}}' AS json)) AS object_counts,
           COALESCE(
               (SELECT array_agg(t.tag ORDER BY t.tag) FROM tags t
                WHERE t.sample_token = f.sample_token AND t.source = 'rules'),
               CAST('{{}}' AS text[])
           ) AS tags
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
    WHERE {embedded}
      AND (CAST(:channel AS text) IS NULL OR f.channel = CAST(:channel AS text))
      AND (
          cardinality(CAST(:tags AS text[])) = 0
          OR f.sample_token IN (
              SELECT sample_token FROM tags
              WHERE source = 'rules' AND tag = ANY(CAST(:tags AS text[]))
              GROUP BY sample_token
              HAVING count(DISTINCT tag) = cardinality(CAST(:tags AS text[]))
          )
      )
      AND (
          NOT CAST(:hide AS boolean)
          OR NOT EXISTS (
              SELECT 1 FROM snapshot_near_duplicates nd
              WHERE nd.frame_token = f.token
                AND nd.version = (SELECT max(version) FROM snapshots)
          )
      )
"""

_SEARCH_SQL = text(
    _SELECT.format(
        score="1 - (f.embedding <=> CAST(:q AS vector))", embedded="f.embedding IS NOT NULL"
    )
    + """
    ORDER BY f.embedding <=> CAST(:q AS vector)
    LIMIT :limit
    """
)

_BROWSE_SQL = text(
    _SELECT.format(score="CAST(NULL AS double precision)", embedded="TRUE")
    + """
    ORDER BY s.name, f.timestamp, f.token
    LIMIT :limit
    """
)


class SearchHit(BaseModel):
    frame_token: str
    scene_name: str
    scene_description: str
    channel: str
    timestamp: int
    score: float | None
    image_url: str
    object_counts: dict[str, int]
    tags: list[str]


def search_frames(
    engine: Engine,
    query_vec: np.ndarray,
    limit: int,
    channel: str | None = None,
    tags: list[str] | None = None,
    hide_near_duplicates: bool = False,
) -> list[SearchHit]:
    """Top-`limit` frames by cosine similarity, optionally restricted to a camera channel and
    to samples carrying all of `tags`."""
    q = "[" + ",".join(f"{float(x):.8f}" for x in query_vec) + "]"
    with engine.begin() as conn:
        # Keep scanning the HNSW index until enough rows pass the channel/tag filters.
        conn.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        rows = (
            conn.execute(
                _SEARCH_SQL,
                {
                    "q": q,
                    "limit": limit,
                    "channel": channel,
                    "tags": sorted(set(tags or [])),
                    "hide": hide_near_duplicates,
                },
            )
            .mappings()
            .all()
        )
    return _hits(rows)


def browse_frames(
    engine: Engine,
    tags: list[str],
    limit: int,
    channel: str | None = None,
    hide_near_duplicates: bool = False,
) -> list[SearchHit]:
    """Frames whose sample carries all `tags`, by scene name then time. No ranking: score=None."""
    with engine.begin() as conn:
        rows = (
            conn.execute(
                _BROWSE_SQL,
                {
                    "limit": limit,
                    "channel": channel,
                    "tags": sorted(set(tags)),
                    "hide": hide_near_duplicates,
                },
            )
            .mappings()
            .all()
        )
    return _hits(rows)


def _hits(rows) -> list[SearchHit]:
    return [SearchHit(**row, image_url=f"/frames/{row['frame_token']}/image") for row in rows]
