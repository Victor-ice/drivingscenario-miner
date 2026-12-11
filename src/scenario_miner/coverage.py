"""Dataset coverage report: how often each rule tag fires, where, and how redundant frames are."""

from sqlalchemy import Engine, text


def _total_samples(conn) -> int:
    return conn.execute(text("SELECT count(*) FROM samples")).scalar_one()


def _tag_counts(conn) -> list[dict]:
    total = _total_samples(conn)
    rows = conn.execute(
        text(
            "SELECT tag, count(DISTINCT sample_token) AS n FROM tags "
            "WHERE source = 'rules' GROUP BY tag ORDER BY tag"
        )
    ).all()
    return [{"tag": t, "samples": n, "share": n / total if total else 0.0} for t, n in rows]


def tag_counts(engine: Engine) -> list[dict]:
    """`[{"tag", "samples", "share"}]` sorted by tag; share = samples / all samples."""
    with engine.connect() as conn:
        return _tag_counts(conn)


def coverage_report(engine: Engine) -> dict:
    with engine.connect() as conn:
        total = _total_samples(conn)
        by_scene: dict[str, dict[str, int]] = {}
        for scene, tag, n in conn.execute(
            text(
                "SELECT s.name, t.tag, count(DISTINCT t.sample_token) "
                "FROM tags t JOIN samples sa ON sa.token = t.sample_token "
                "JOIN scenes s ON s.token = sa.scene_token "
                "WHERE t.source = 'rules' GROUP BY s.name, t.tag ORDER BY s.name, t.tag"
            )
        ):
            by_scene.setdefault(scene, {})[tag] = n
        cooccurrence: dict[str, dict[str, int]] = {}
        for a, b, n in conn.execute(
            text(
                "SELECT a.tag, b.tag, count(*) FROM tags a JOIN tags b "
                "ON a.sample_token = b.sample_token AND a.source = 'rules' AND b.source = 'rules' "
                "GROUP BY a.tag, b.tag ORDER BY a.tag, b.tag"
            )
        ):
            cooccurrence.setdefault(a, {})[b] = n
        with_can = conn.execute(
            text("SELECT count(*) FROM ego_states WHERE has_can")
        ).scalar_one()
        pairs, p50, p90, p99, above = conn.execute(
            text(
                "SELECT count(*), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY cosine), "
                "percentile_cont(0.9) WITHIN GROUP (ORDER BY cosine), "
                "percentile_cont(0.99) WITHIN GROUP (ORDER BY cosine), "
                "count(*) FILTER (WHERE cosine > 0.95) FROM frame_similarity"
            )
        ).one()
        tags = _tag_counts(conn)
    return {
        "total_samples": total,
        "tags": tags,
        "by_scene": by_scene,
        "cooccurrence": cooccurrence,
        "can": {"with": with_can, "without": total - with_can},
        "redundancy": {
            "pairs": pairs,
            "quantiles": {"p50": p50, "p90": p90, "p99": p99},
            "above_0_95": above,
        },
    }
