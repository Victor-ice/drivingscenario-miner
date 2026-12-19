"""Tag front-camera pictures with a vision-language model (VLM), model-agnostic.

The real model lives behind the `VlmModel` protocol (a separate Docker service installs it);
nothing here imports transformers or torch. `vlm_answers` keeps every answer per (picture,
version), so a changed prompt or model never overwrites an earlier run there. `tags` gets
`source = 'vlm'` rows only and holds the latest answered version per picture (a new answer
replaces that picture's earlier VLM tags).
"""

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from scenario_miner.config import Settings, get_settings
from scenario_miner.db import Frame, Tag, VlmAnswer

log = logging.getLogger(__name__)

VISUAL_TAGS: tuple[str, ...] = (
    "night",
    "rain",
    "at_intersection",
    "pedestrian_in_path",
    "pedestrian_on_crosswalk",
    "cyclist",
    "congestion",
    "first_in_line",
)

# Frozen before the full run and before any judging: the hash is part of the version, so any
# edit to this text is a new version. Definitions follow the week 2 rules in plain words.
PROMPT = """\
You are looking at one picture from the front camera of a car. \
Answer eight yes/no questions about it.

- night: it is night or very dark (lit mostly by headlights and street lights).
- rain: it is raining now (falling rain, raindrops on the lens or wipers at work), \
not just a wet road.
- at_intersection: the car is inside a junction, in the crossing area itself, \
not on a normal road and not waiting on the approach.
- pedestrian_in_path: a pedestrian is ahead of the car, roughly within 20 m and inside \
the car's lane or path (about one lane wide, centred on the car).
- pedestrian_on_crosswalk: a pedestrian is standing on or walking across a marked \
crosswalk near the car (within about 30 m).
- cyclist: a person riding a bicycle (not a motorcycle) is within about 30 m of the car.
- congestion: dense traffic is visible: several vehicles queued close ahead of the car, \
going the same way as the car (not oncoming, not parked).
- first_in_line: a painted stop line across the car's lane is visible ahead, within about \
15 m, and no vehicle is between the car and that line (the car is first in the queue at the line).

Reply with ONLY a JSON object with exactly these 8 keys, each "yes" or "no". \
Use this form:
{"night": "yes or no", "rain": "yes or no", "at_intersection": "yes or no", \
"pedestrian_in_path": "yes or no", "pedestrian_on_crosswalk": "yes or no", \
"cyclist": "yes or no", "congestion": "yes or no", "first_in_line": "yes or no"}"""


def prompt_hash() -> str:
    """First 8 hex characters of the SHA-256 of `PROMPT`."""
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:8]


class VlmModel(Protocol):
    name: str
    revision: str

    def answer(self, image_path: Path, prompt: str) -> str: ...


class FakeVlm:
    """A scripted model for tests: returns the replies in order (the last one repeats).

    With `open_images=True` it first opens each picture like a real model, so a missing or
    broken file raises the same `OSError`.
    """

    def __init__(
        self,
        replies: Sequence[str],
        name: str = "fake-vlm",
        revision: str = "0000000000000000",
        open_images: bool = False,
    ) -> None:
        self.replies = list(replies)
        self.name = name
        self.revision = revision
        self.open_images = open_images
        self.calls: list[tuple[Path, str]] = []

    def answer(self, image_path: Path, prompt: str) -> str:
        if self.open_images:
            from PIL import Image

            with Image.open(image_path) as image:
                image.load()
        index = min(len(self.calls), len(self.replies) - 1)
        self.calls.append((image_path, prompt))
        return self.replies[index]


def get_vlm(settings: Settings | None = None) -> VlmModel:
    """The real model, pinned by name and revision in the settings.

    Only the `vlm` service image installs the `vlm` extra (transformers) that
    `scenario_miner.vlm_model` needs; elsewhere this raises a clear error. Any other import
    error propagates with its real cause.
    """
    settings = settings or get_settings()
    try:
        from scenario_miner.vlm_model import load_vlm
    except ModuleNotFoundError as exc:
        if exc.name not in ("scenario_miner.vlm_model", "transformers"):
            raise
        raise RuntimeError(
            f"No real VLM is installed (missing {exc.name}): run `vlm-tag` in the `vlm` "
            "Compose service (it installs the model libraries and pins the model)."
        ) from exc
    return load_vlm(settings.vlm_model, settings.vlm_revision)


def vlm_version(model: VlmModel) -> str:
    return f"{model.name}@{model.revision[:8]}+p{prompt_hash()}"


def parse_answer(text: str) -> dict[str, bool] | None:
    """The 8 yes/no answers from a model reply, or None.

    Tolerates code fences and prose around the JSON object. Needs all 8 keys, each the string
    "yes" or "no" (any case, surrounding spaces and a trailing period allowed) or a JSON
    boolean; extra keys are ignored.
    """
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        out: dict[str, bool] = {}
        for tag in VISUAL_TAGS:
            value = _yes_no(obj.get(tag))
            if value is None:
                break
            out[tag] = value
        else:
            return out
    return None


def _yes_no(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip().rstrip(".").strip().lower()
        if word in ("yes", "no"):
            return word == "yes"
    return None


@dataclass(frozen=True)
class VlmRunResult:
    answered: int  # pictures with a parsed answer stored in this run
    skipped_existing: int  # pictures that already had an ok answer for this version
    unparseable: int  # pictures stored with ok=False (two unparseable replies)
    unreadable: int = 0  # missing or broken picture files: nothing stored, the next run retries


def run_vlm_tagging(
    engine: Engine, model: VlmModel, data_root: Path, limit: int | None = None
) -> VlmRunResult:
    """Ask `model` about every CAM_FRONT keyframe without an ok answer for this version."""
    version = vlm_version(model)
    with Session(engine) as session:
        pictures = session.execute(
            select(Frame.sample_token, Frame.filename)
            .where(Frame.channel == "CAM_FRONT")
            .order_by(Frame.sample_token)
        ).all()
        done = set(
            session.scalars(
                select(VlmAnswer.sample_token).where(
                    VlmAnswer.version == version, VlmAnswer.ok.is_(True)
                )
            )
        )
    todo = [(token, name) for token, name in pictures if token not in done]
    skipped = len(pictures) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    answered = unparseable = unreadable = 0
    for i, (token, filename) in enumerate(todo, start=1):
        path = data_root / filename
        try:
            raw = model.answer(path, PROMPT)
            parsed = parse_answer(raw)
            if parsed is None:  # one retry
                raw = model.answer(path, PROMPT)
                parsed = parse_answer(raw)
        except OSError as exc:  # missing or broken picture: skip it, keep the run going
            log.warning("unreadable picture %s (%s): %s", token, filename, exc)
            unreadable += 1
            continue
        _store(engine, token, version, raw, parsed)
        if parsed is None:
            unparseable += 1
            log.warning("unparseable answer for %s: %r", token, raw[:200])
        else:
            answered += 1
        if i % 25 == 0 or i == len(todo):
            log.info("vlm-tag: %d/%d pictures", i, len(todo))
    return VlmRunResult(answered, skipped, unparseable, unreadable)


def _store(
    engine: Engine, sample_token: str, version: str, raw: str, parsed: dict[str, bool] | None
) -> None:
    ok = parsed is not None
    with Session(engine) as session, session.begin():
        stmt = insert(VlmAnswer).values(
            sample_token=sample_token, version=version, raw=raw, answers=parsed, ok=ok
        )
        session.execute(
            stmt.on_conflict_do_update(
                index_elements=["sample_token", "version"],
                set_={"raw": stmt.excluded.raw, "answers": stmt.excluded.answers, "ok": ok},
            )
        )
        if parsed is None:
            return
        session.execute(delete(Tag).where(Tag.sample_token == sample_token, Tag.source == "vlm"))
        session.add_all(
            Tag(
                sample_token=sample_token,
                tag=tag,
                source="vlm",
                version=version,
                detail={"raw": raw},
            )
            for tag, yes in parsed.items()
            if yes
        )
