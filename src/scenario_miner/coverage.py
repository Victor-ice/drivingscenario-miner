"""Dataset coverage report: how often each rule tag fires, where, and how redundant frames are."""

from sqlalchemy import Engine, text

from scenario_miner.tags.rules import RULES

# Redundancy histogram: bins of this width from HIST_FROM up to 1.0; lower values are one count.
HIST_FROM = 0.80
HIST_STEP = 0.01
HIST_BINS = 20


def _total_samples(conn) -> int:
    return conn.execute(text("SELECT count(*) FROM samples")).scalar_one()


def _tag_names(conn) -> list[str]:
    """Every rule tag, plus any other rule tag in the table, so a tag with 0 hits still shows."""
    stored = conn.execute(text("SELECT DISTINCT tag FROM tags WHERE source = 'rules'")).scalars()
    return sorted(set(RULES) | set(stored))


def _tag_counts(conn, names: list[str]) -> list[dict]:
    total = _total_samples(conn)
    counts = dict(
        conn.execute(
            text(
                "SELECT tag, count(DISTINCT sample_token) FROM tags "
                "WHERE source = 'rules' GROUP BY tag"
            )
        ).all()
    )
    return [
        {"tag": t, "samples": counts.get(t, 0), "share": counts.get(t, 0) / total if total else 0.0}
        for t in names
    ]


def tag_counts(engine: Engine) -> list[dict]:
    """`[{"tag", "samples", "share"}]` for every rule tag (0 if it never fired), sorted by tag."""
    with engine.connect() as conn:
        return _tag_counts(conn, _tag_names(conn))


def _histogram(conn) -> dict:
    """Pairs per similarity bin [from, from + HIST_STEP); 1.0 goes in the last bin."""
    rows = conn.execute(
        text(
            "SELECT LEAST(floor((cosine - :lo) / :step)::int, :n - 1) AS bin, count(*) "
            "FROM frame_similarity GROUP BY bin"
        ),
        {"lo": HIST_FROM, "step": HIST_STEP, "n": HIST_BINS},
    ).all()
    counts = dict(rows)
    return {
        "below": sum(n for b, n in counts.items() if b < 0),
        "bins": [
            {"from": round(HIST_FROM + i * HIST_STEP, 2), "pairs": counts.get(i, 0)}
            for i in range(HIST_BINS)
        ],
    }


def coverage_report(engine: Engine) -> dict:
    with engine.connect() as conn:
        total = _total_samples(conn)
        names = _tag_names(conn)
        scenes = conn.execute(text("SELECT name FROM scenes ORDER BY name")).scalars().all()
        by_scene = {s: dict.fromkeys(names, 0) for s in scenes}
        for scene, tag, n in conn.execute(
            text(
                "SELECT s.name, t.tag, count(DISTINCT t.sample_token) "
                "FROM tags t JOIN samples sa ON sa.token = t.sample_token "
                "JOIN scenes s ON s.token = sa.scene_token "
                "WHERE t.source = 'rules' GROUP BY s.name, t.tag"
            )
        ):
            by_scene[scene][tag] = n
        cooccurrence = {a: dict.fromkeys(names, 0) for a in names}
        for a, b, n in conn.execute(
            text(
                "SELECT a.tag, b.tag, count(*) FROM tags a JOIN tags b "
                "ON a.sample_token = b.sample_token AND a.source = 'rules' AND b.source = 'rules' "
                "GROUP BY a.tag, b.tag"
            )
        ):
            cooccurrence[a][b] = n
        with_can = conn.execute(text("SELECT count(*) FROM ego_states WHERE has_can")).scalar_one()
        pairs, p50, p90, p99, above = conn.execute(
            text(
                "SELECT count(*), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY cosine), "
                "percentile_cont(0.9) WITHIN GROUP (ORDER BY cosine), "
                "percentile_cont(0.99) WITHIN GROUP (ORDER BY cosine), "
                "count(*) FILTER (WHERE cosine > 0.95) FROM frame_similarity"
            )
        ).one()
        histogram = _histogram(conn)
        tags = _tag_counts(conn, names)
        latest = conn.execute(
            text(
                "SELECT version, drop_name, counts, near_dup_cutoff FROM snapshots "
                "ORDER BY version DESC LIMIT 1"
            )
        ).first()
    snapshot = (
        {
            "version": latest.version,
            "drop_name": latest.drop_name,
            "near_duplicates": int(latest.counts.get("near_duplicates", 0)),
            "near_dup_cutoff": latest.near_dup_cutoff,
        }
        if latest
        else None
    )
    return {
        "total_samples": total,
        "tags": tags,
        "by_scene": by_scene,
        "cooccurrence": cooccurrence,
        "can": {"with": with_can, "without": total - with_can},
        "snapshot": snapshot,
        "redundancy": {
            "pairs": pairs,
            "quantiles": {"p50": p50, "p90": p90, "p99": p99},
            # 0.95 is a fixed reference line for the distribution (the week 2 provisional value);
            # frames are marked with the snapshot's own near_dup_cutoff (0.99 since week 3)
            "above_0_95": above,
            "histogram": histogram,
        },
    }
