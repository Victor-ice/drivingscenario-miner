"""Build contact sheets and a judging file for the pictures where the VLM and the rules disagree.

Run inside the api container (after `scenario-miner vlm-tag`):
    docker compose run --rm api python scripts/vlm_sheets.py [OUT_DIR] [--version V]

Refuses to run if OUT_DIR (default .superpowers/vlm-check) already holds a judging.md, so a
filled-in judging file is never overwritten: move it away or pass a new OUT_DIR.

Writes to OUT_DIR (git-ignored: the sheets are composites of nuScenes images, CC BY-NC-SA):
<tag>.jpg (up to 40 sampled pictures over all tags, stratified by tag, seed 0), judging.md with a
"?" per picture, judging.original-blank.md (an untouched copy), and key.json (which method said
yes, for the report only). The sheets and judging.md never say which method said what.
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy import select
from sqlalchemy.orm import Session

from scenario_miner.config import get_settings
from scenario_miner.db import Frame, Sample, Scene, make_engine
from scenario_miner.vlm_report import (
    default_version,
    disagreements,
    sample_disagreements,
    tag_definitions,
)

try:  # run as a script (scripts/ is on sys.path) or loaded by file path in tests
    from contact_sheets import FONT, grid, tile
except ImportError:  # pragma: no cover
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "contact_sheets", Path(__file__).with_name("contact_sheets.py")
    )
    _cs = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_cs)
    FONT, grid, tile = _cs.FONT, _cs.grid, _cs.tile

OUT_DIR = Path(".superpowers/vlm-check")
N = 40
SEED = 0
COLS = 3
WRAP = 150


def wrap(text: str, width: int = WRAP) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return [*lines, cur] if cur else lines


def banner(width: int, lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (width, 10 + 22 * len(lines)), "#fff6c2")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((6, 6 + 22 * i), line, fill="black", font=FONT)
    return img


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    version = None
    if "--version" in args:
        i = args.index("--version")
        version = args[i + 1]
        del args[i : i + 2]
    out_dir = Path(args[0]) if args else OUT_DIR
    if (out_dir / "judging.md").exists():
        print(
            f"error: {out_dir / 'judging.md'} already exists (it may hold judgements); "
            "move it away or pass another output directory",
            file=sys.stderr,
        )
        return 1
    settings = get_settings()
    version = version or default_version(settings)
    engine = make_engine(settings.database_url)
    pool = disagreements(engine, version)
    chosen = sample_disagreements(pool, N, SEED)
    definitions = tag_definitions()
    out_dir.mkdir(parents=True, exist_ok=True)
    judging = [
        "# Picture check judging",
        "",
        "How to fill this in:",
        "- Open `<tag>.jpg` (same folder) for the tag you are judging.",
        "- For each line below replace `?` with `y` (the tag is true for that picture) or `n`.",
        "- Use `?` to skip a picture you cannot tell; skipped pictures are excluded.",
        "- The number `#<i>` is the label on the picture.",
        "",
    ]
    key = []
    counts: dict[str, int] = {}
    with Session(engine) as s:
        scenes = dict(
            s.execute(
                select(Sample.token, Scene.name).join(Scene, Scene.token == Sample.scene_token)
            ).all()
        )
        files = dict(
            s.execute(
                select(Frame.sample_token, Frame.filename).where(Frame.channel == "CAM_FRONT")
            ).all()
        )
    for tag in sorted({c[1] for c in chosen}):
        items = sorted((c for c in chosen if c[1] == tag), key=lambda c: (scenes[c[0]], c[0]))
        instruction = f"y if {definitions[tag]}"
        counts[tag] = len(items)
        judging += [f"## {tag}", "", instruction, ""]
        tiles = []
        for i, (sample, _, rules_yes, vlm_yes) in enumerate(items, 1):
            scene = scenes[sample]
            tiles.append(tile(settings.nuscenes_root / files[sample], [f"#{i} {scene}", f"{tag}?"]))
            judging.append(f"- #{i} {scene} {sample} {tag}: ?")
            key.append({"sample": sample, "tag": tag, "rules_yes": rules_yes, "vlm_yes": vlm_yes})
        judging.append("")
        body = grid(tiles, COLS)
        head = banner(body.width, [f"{tag}: judge each picture.", *wrap(instruction)])
        sheet = Image.new("RGB", (body.width, body.height + head.height), "white")
        sheet.paste(head, (0, 0))
        sheet.paste(body, (0, head.height))
        sheet.save(out_dir / f"{tag}.jpg", quality=85)
    text = "\n".join(judging)
    (out_dir / "judging.md").write_text(text, encoding="utf-8")
    (out_dir / "judging.original-blank.md").write_text(text, encoding="utf-8")
    (out_dir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"version {version}")
    print(f"disagreements in database: {len(pool)}")
    for tag, n in counts.items():
        print(f"{tag}: {n} pictures on sheet {out_dir / (tag + '.jpg')}")
    print(f"total pictures to judge: {len(chosen)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
