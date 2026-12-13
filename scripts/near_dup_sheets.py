"""Build contact sheets and a judging file for choosing the near-duplicate cut-off by eye.

Run inside the api container (after `scenario-miner tag`, which fills frame_similarity):
    docker compose run --rm api python scripts/near_dup_sheets.py [OUT_DIR]

Refuses to run if OUT_DIR (default .superpowers/near-dup-check) already holds a judging.md, so a
filled-in judging file is never overwritten: move it away or pass a new OUT_DIR.

Writes to .superpowers/near-dup-check/ (git-ignored: the sheets are composites of nuScenes
images, which are CC BY-NC-SA). Per similarity band: band_<lo>-<hi>.jpg with up to 8 seeded
pairs of consecutive frames (A, B side by side), and one shared judging.md with a "?" per pair.
"""

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, aliased

from scenario_miner.config import get_settings
from scenario_miner.db import Frame, FrameSimilarity, Sample, Scene

try:  # run as a script (scripts/ is on sys.path) or loaded by file path in tests
    from contact_sheets import FONT, TILE_W, grid, tile
except ImportError:  # pragma: no cover
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "contact_sheets", Path(__file__).with_name("contact_sheets.py")
    )
    _cs = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_cs)
    FONT, TILE_W, grid, tile = _cs.FONT, _cs.TILE_W, _cs.grid, _cs.tile

OUT_DIR = Path(".superpowers/near-dup-check")
SEED = 7
PAIRS_PER_BAND = 8
BANDS = [(0.90, 0.93), (0.93, 0.95), (0.95, 0.97), (0.97, 0.99), (0.99, 1.0)]
PASS_RATE = 0.9
INSTRUCTION = (
    "y = B shows nothing new compared with A (a near-duplicate); "
    "n = something changed (moved, new object, different view)"
)


def band_label(lo: float, hi: float) -> str:
    return f"{lo:.2f}-{hi:.2f}"


def in_band(cosine: float, lo: float, hi: float) -> bool:
    """[lo, hi), except the top band is closed at 1.0."""
    return lo <= cosine < hi or (hi >= 1.0 and cosine == 1.0 and lo <= 1.0)


def choose_cutoff(judgements: dict[str, list[bool]]) -> float | None:
    """Lowest band lower edge from which every band at or above has >= 90% "nothing new".

    Keys are band labels "<lo>-<hi>"; bands without judgements are ignored. None if even the
    top judged band is not clean enough.
    """
    edges = sorted(((float(k.split("-")[0]), v) for k, v in judgements.items() if v), reverse=True)
    cutoff = None
    for lo, votes in edges:
        if sum(votes) / len(votes) < PASS_RATE:
            break
        cutoff = lo
    return cutoff


def banner(width: int, text: str) -> Image.Image:
    img = Image.new("RGB", (width, 34), "#fff6c2")
    ImageDraw.Draw(img).text((6, 8), text, fill="black", font=FONT)
    return img


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out_dir = Path(args[0]) if args else OUT_DIR
    if (out_dir / "judging.md").exists():
        print(
            f"error: {out_dir / 'judging.md'} already exists (it may hold judgements); "
            "move it away or pass another output directory",
            file=sys.stderr,
        )
        return 1
    settings = get_settings()
    root = settings.nuscenes_root
    engine = create_engine(settings.database_url)
    out_dir.mkdir(parents=True, exist_ok=True)
    judging = [
        "# Near-duplicate judging",
        "",
        INSTRUCTION,
        "",
        "How to fill this in:",
        "- Open `band_<lo>-<hi>.jpg` (same folder): each pair is frame A (left) and B (right).",
        "- For each line below replace `?` with `y` or `n` as described above.",
        "- Use `?` to skip a pair you cannot tell; skipped pairs are excluded.",
        "- The number `#<i>` is the label on the picture.",
        "",
    ]
    counts: dict[str, tuple[int, int]] = {}
    with Session(engine) as s:
        a, b = aliased(Frame), aliased(Frame)
        rows = s.execute(
            select(FrameSimilarity.cosine, a, b, Scene.name)
            .join(a, a.token == FrameSimilarity.prev_frame_token)
            .join(b, b.token == FrameSimilarity.frame_token)
            .join(Sample, Sample.token == b.sample_token)
            .join(Scene, Scene.token == Sample.scene_token)
            .order_by(Scene.name, b.channel, b.timestamp, b.token)
        ).all()
        for lo, hi in BANDS:
            label = band_label(lo, hi)
            pairs = [r for r in rows if in_band(r[0], lo, hi)]
            n_total = len(pairs)
            if n_total > PAIRS_PER_BAND:
                picked = sorted(random.Random(SEED).sample(range(n_total), PAIRS_PER_BAND))
                pairs = [pairs[i] for i in picked]
            counts[label] = (len(pairs), n_total)
            lines = [f"## band {label}", ""]
            if n_total < PAIRS_PER_BAND:
                lines += [f"Only {n_total} pair(s) in this band; all are shown.", ""]
            tiles: list[Image.Image] = []
            for i, (cos, fa, fb, scene) in enumerate(pairs, 1):
                head = f"#{i} {label} {scene} {fb.channel}"
                sim = f"sim {cos:.3f}"
                tiles.append(tile(root / fa.filename, [head, sim, "A (earlier)"]))
                tiles.append(tile(root / fb.filename, [head, sim, "B (later)"]))
                lines.append(f"- #{i} {label} {fa.token} {fb.token} (sim {cos:.3f}): ?")
            if tiles:
                body = grid(tiles, 2)
                sheet = Image.new("RGB", (body.width, body.height + 68), "white")
                sheet.paste(banner(body.width, f"Band {label}: judge each pair."), (0, 0))
                sheet.paste(banner(body.width, INSTRUCTION), (0, 34))
                sheet.paste(body, (0, 68))
                sheet.save(out_dir / f"band_{label}.jpg", quality=85)
            judging += [*lines, ""]
    (out_dir / "judging.md").write_text("\n".join(judging), encoding="utf-8")
    for label, (shown, total) in counts.items():
        print(f"band {label}: {total} pairs in database, {shown} on sheet")
    print(f"total pairs: {sum(t for _, t in counts.values())}")
    print(f"total lines to judge: {sum(n for n, _ in counts.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
