"""Build contact sheets and a judging file for hand-checking the rule tags.

Run inside the api container (after `scenario-miner tag`):
    docker compose run --rm api python scripts/contact_sheets.py [OUT_DIR]

Refuses to run if OUT_DIR (default .superpowers/tag-check) already holds a judging.md, so a
filled-in judging file and the sheets it refers to are never overwritten: move them away or
pass a new OUT_DIR.

Writes to .superpowers/tag-check/ (git-ignored: the sheets are composites of nuScenes images,
which are CC BY-NC-SA, so they stay local). For each tag with hits: <tag>.jpg, and one shared
judging.md with a "?" per hit for the owner to replace by y / n.
"""

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from scenario_miner.config import get_settings
from scenario_miner.db import Frame, Sample, Scene, Tag

OUT_DIR = Path(".superpowers/tag-check")
MAX_HITS = 10
SEED = 0
TILE_W = 480
LABEL_H = 74
# Tags whose image cannot prove the tag: show the CAM_FRONT image this long before as well (s).
EARLIER_S = {
    "stopped": 1.0,
    "turning_left": 1.0,
    "turning_right": 1.0,
    "hard_braking": 1.0,
    "cut_in": 2.0,
    "ego_lane_change": 1.0,
}
ALL_HITS = {"cut_in"}

# One line of plain words per tag: what "correct" means for the judge. This is the wording the
# owner judged rules-v1 against (pedestrian_in_path, cut_in and first_in_line were clarified
# by hand in judging.md before judging, and copied back here).
RULE_LINES = {
    "at_intersection": "y if the car is inside a junction (the crossing area itself), not on a "
    "normal road or waiting on the approach.",
    "pedestrian_in_path": "y if a pedestrian is roughly in our path ahead: within about 20 m in "
    "front and about 2.5 m either side of the car's centre line (about one lane wide).",
    "pedestrian_on_crosswalk": "y if a pedestrian is standing on or walking across a marked "
    "crosswalk near the car.",
    "cyclist": "y if a person riding a bicycle (not a motorcycle) is within about 30 m.",
    "stopped": "y if the car is standing still (speed under 0.5 m/s: compare with the image "
    "from 1 s earlier).",
    "turning_left": "y if the car is turning left (it is moving and the heading is turning left).",
    "turning_right": "y if the car is turning right (it is moving and the heading is turning "
    "right).",
    "hard_braking": "y if the car is braking hard (about 3 m/s^2 or more) while the driver "
    "presses the brake.",
    "rain": "y if it is raining in the image (this tag comes from the scene description).",
    "ego_lane_change": "y if our car moves from one lane into a neighbouring lane (compare "
    "with 1 s earlier).",
    "cut_in": "y if another vehicle moves into OUR lane ahead of us from the side; n if it "
    "is crossing traffic or was always ahead of us. Compare with the picture ~2 s earlier; the "
    "label's 'lateral A -> B m' is how far to the side the car was (up to 3 s before) and is "
    "now, and 'x' is how far ahead it is now. Several cars may be visible: look for the one at "
    "about that distance ahead.",
    "first_in_line": "y if our car is stopped at (or within about 15 m of) a stop line ahead, "
    "with no vehicle between us and the line (first in the queue).",
    "congestion": "y if the car is moving slowly in dense traffic with several vehicles "
    "ahead.",
    "night": "y if the image is a night scene (dark).",
}


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


FONT = _font(15)


def short_detail(tag: str, d: dict) -> str:
    """The key numbers of a tag's detail dict, short."""
    d = d or {}
    f = lambda k: d.get(k)  # noqa: E731
    if tag == "cut_in":
        return f"lat {f('lateral_from')} -> {f('lateral_to')} m  x {f('x')} m"
    if tag in ("pedestrian_in_path", "pedestrian_on_crosswalk", "cyclist"):
        return f"x {f('x')} m  y {f('y')} m"
    if tag == "stopped":
        return f"speed {f('speed_mps')} m/s"
    if tag in ("turning_left", "turning_right"):
        return f"yaw {f('yaw_rate')} rad/s  speed {f('speed_mps')} m/s"
    if tag == "hard_braking":
        return f"min accel {f('long_accel_min')} m/s^2"
    if tag == "first_in_line":
        return f"stop line x {f('stop_line_x')} m  y {f('stop_line_y')} m"
    if tag == "congestion":
        return f"{f('vehicles')} vehicles ahead  nearest x {f('x')} y {f('y')}"
    if tag == "night":
        return f"brightness {f('brightness')}"
    if tag == "ego_lane_change":
        return f"signal on: {f('signal_on')}"
    if tag == "at_intersection":
        return f"ego at ({round(f('x') or 0)}, {round(f('y') or 0)})"
    if tag == "rain":
        return str(f("description") or "")[:48]
    return ""


def tile(path: Path | None, lines: list[str], missing: str = "no image") -> Image.Image:
    """A labelled CAM_FRONT image, TILE_W wide; `missing` is written when there is no image."""
    img = Image.new("RGB", (TILE_W, LABEL_H + TILE_W * 9 // 16), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines[:3]):
        draw.text((6, 4 + i * 23), line, fill="black", font=FONT)
    if path is not None and path.exists():
        with Image.open(path) as src:
            pic = src.convert("RGB")
            pic = pic.resize((TILE_W, round(pic.height * TILE_W / pic.width)))
            img.paste(pic, (0, LABEL_H))
    else:
        draw.text((6, LABEL_H + 20), missing, fill="gray", font=FONT)
    return img


def grid(tiles: list[Image.Image], cols: int) -> Image.Image:
    rows = -(-len(tiles) // cols)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * (w + 6), rows * (h + 6)), "#888888")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (w + 6), (i // cols) * (h + 6)))
    return sheet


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
        "# Tag judging",
        "",
        "How to fill this in:",
        "- Open `<tag>.jpg` (same folder) for the tag you are judging.",
        "- For each line below replace `?` with `y` (the tag is right) or `n` (it is wrong).",
        "- Use `?` to skip a hit you cannot tell; skipped hits are excluded from precision.",
        "- The number `#<i>` is the label on the picture.",
        "",
    ]
    summary: dict[str, int] = {}
    with Session(engine) as s:
        samples = {
            smp.token: smp
            for smp in s.scalars(select(Sample))
        }
        scenes = {sc.token: sc.name for sc in s.scalars(select(Scene))}
        front = {
            f.sample_token: f.filename
            for f in s.scalars(select(Frame).where(Frame.channel == "CAM_FRONT"))
        }
        by_scene: dict[str, list[Sample]] = {}
        for smp in samples.values():
            by_scene.setdefault(smp.scene_token, []).append(smp)
        for lst in by_scene.values():
            lst.sort(key=lambda x: x.timestamp)

        def earlier(smp: Sample, seconds: float) -> Sample | None:
            target = smp.timestamp - seconds * 1e6
            cands = [x for x in by_scene[smp.scene_token] if x.timestamp < smp.timestamp]
            if not cands:
                return None
            best = min(cands, key=lambda x: abs(x.timestamp - target))
            return best if abs(best.timestamp - target) <= 0.3e6 else None

        tags = {}
        for t in s.scalars(select(Tag).where(Tag.source == "rules")):
            tags.setdefault(t.tag, []).append(t)

        for tag in sorted(tags, key=lambda k: list(RULE_LINES).index(k) if k in RULE_LINES else 99):
            hits = sorted(
                tags[tag],
                key=lambda t: (
                    scenes[samples[t.sample_token].scene_token],
                    samples[t.sample_token].timestamp,
                    t.sample_token,
                ),
            )
            if tag not in ALL_HITS and len(hits) > MAX_HITS:
                picked = sorted(random.Random(SEED).sample(range(len(hits)), MAX_HITS))
                hits = [hits[i] for i in picked]
            summary[tag] = len(hits)
            tiles: list[Image.Image] = []
            lines = [f"## {tag}", "", RULE_LINES.get(tag, "(no rule line)"), ""]
            for i, t in enumerate(hits, 1):
                smp = samples[t.sample_token]
                scene = scenes[smp.scene_token]
                head = f"#{i} {scene}"
                info = short_detail(tag, t.detail)
                if tag == "cut_in":
                    info = info.replace("lat ", "lateral ")
                cur = tile(root / front[smp.token] if smp.token in front else None,
                           [head, info, "now"])
                if tag in EARLIER_S:
                    prev = earlier(smp, EARLIER_S[tag])
                    tiles.append(
                        tile(
                            root / front[prev.token] if prev and prev.token in front else None,
                            [head, info, f"earlier (~{EARLIER_S[tag]:g} s before)"],
                            missing="no earlier image",
                        )
                    )
                tiles.append(cur)
                lines.append(f"- #{i} {scene} {smp.token}: ?")
            cols = 4 if tag in EARLIER_S else 3
            grid(tiles, cols).save(out_dir / f"{tag}.jpg", quality=85)
            judging += [*lines, ""]
    (out_dir / "judging.md").write_text("\n".join(judging), encoding="utf-8")
    for tag, n in summary.items():
        print(f"{tag}: {n} hits on sheet")
    print(f"total lines to judge: {sum(summary.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
