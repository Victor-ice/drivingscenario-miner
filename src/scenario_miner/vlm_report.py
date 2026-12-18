"""Measure the VLM's tags against the rule tags and the owner's own judgements.

Reads `vlm_answers` (one row per picture and version) and the rule tags (`tags`, source
'rules'); writes nothing. Only answers with `ok = True` count anywhere.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from scenario_miner.config import Settings
from scenario_miner.db import Tag, VlmAnswer
from scenario_miner.vlm import PROMPT, VISUAL_TAGS, prompt_hash

Judgements = dict[str, list[tuple[str, str]]]
Disagreement = tuple[str, str, bool, bool]  # sample, tag, rules_yes, vlm_yes

_HEADING = re.compile(r"^##\s+(\S+)\s*$")
_LINE = re.compile(r"^\s*-\s+#\d+\s+\S+\s+(\w+)[^:\n]*:(.*)$")
_ANSWER = re.compile(r"(?<![A-Za-z])(yes|no|y|n|\?)(?![A-Za-z])", re.IGNORECASE)


def default_version(settings: Settings) -> str:
    """The version string the real run wrote (same format as `vlm.vlm_version`), no model."""
    return f"{settings.vlm_model}@{settings.vlm_revision[:8]}+p{prompt_hash()}"


def split_version(version: str) -> tuple[str, str, str]:
    """(model, revision8, prompt hash8) from `<model>@<rev8>+p<hash8>`."""
    name, _, rest = version.rpartition("@")
    revision, _, phash = rest.partition("+p")
    return name, revision, phash


def tag_definitions() -> dict[str, str]:
    """The plain-words definition of each tag, exactly as worded in the VLM prompt."""
    found = {}
    for tag in VISUAL_TAGS:
        match = re.search(rf"^- {tag}: (.+)$", PROMPT, re.MULTILINE)
        if match:
            found[tag] = match.group(1).strip()
    return found


def parse_judging(path: Path) -> Judgements:
    """tag -> [(sample_token, "y"|"n"|"?")] from a judging file.

    Lines are `- #<i> <scene> <sample_token>[ <tag>]: <answer>[ more text]` under `## <tag>`
    headings; the answer is the first y/n/? after the colon (a bare "yes" counts as y).
    Lines with no answer are ignored.
    """
    out: Judgements = {}
    tag = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        heading = _HEADING.match(line)
        if heading:
            tag = heading.group(1)
            continue
        match = _LINE.match(line)
        if tag is None or not match:
            continue
        answer = _ANSWER.search(match.group(2))
        if answer:
            out.setdefault(tag, []).append((match.group(1), answer.group(1)[0].lower()))
    return out


def _vlm_answers(engine: Engine, version: str) -> tuple[dict[str, dict[str, bool]], set[str]]:
    """(sample -> answers for ok rows, samples whose answer failed)."""
    ok: dict[str, dict[str, bool]] = {}
    failed: set[str] = set()
    with Session(engine) as s:
        for sample, answers, good in s.execute(
            select(VlmAnswer.sample_token, VlmAnswer.answers, VlmAnswer.ok).where(
                VlmAnswer.version == version
            )
        ):
            if good and answers:
                ok[sample] = answers
            else:
                failed.add(sample)
    return ok, failed


def _rule_hits(engine: Engine) -> dict[str, set[str]]:
    hits: dict[str, set[str]] = defaultdict(set)
    with Session(engine) as s:
        for sample, tag in s.execute(
            select(Tag.sample_token, Tag.tag).where(Tag.source == "rules", Tag.tag.in_(VISUAL_TAGS))
        ):
            hits[sample].add(tag)
    return hits


def picture_count(engine: Engine, version: str) -> int:
    """Pictures with a usable (ok) answer for this version."""
    return len(_vlm_answers(engine, version)[0])


def agreement_with_owner(
    engine: Engine,
    version: str,
    judgements: Judgements,
    excluded: dict[str, int] | None = None,
) -> dict[str, tuple[int, int]]:
    """Per tag (VLM agrees with the owner's y/n, judged), for the eight visual tags.

    "?" lines are left out. Pictures whose VLM answer failed (or is missing) are also left
    out; their number per tag is added to `excluded` when given.
    """
    ok, _ = _vlm_answers(engine, version)
    result: dict[str, tuple[int, int]] = {}
    for tag in VISUAL_TAGS:
        agree = judged = skipped = 0
        for sample, answer in judgements.get(tag, []):
            if answer not in ("y", "n"):
                continue
            if sample not in ok:
                skipped += 1
                continue
            judged += 1
            agree += ok[sample].get(tag, False) == (answer == "y")
        if judged:
            result[tag] = (agree, judged)
        if skipped and excluded is not None:
            excluded[tag] = skipped
    return result


def disagreements(engine: Engine, version: str) -> list[Disagreement]:
    """Every (picture, tag) where the rules and the VLM disagree, over the ok pictures."""
    ok, _ = _vlm_answers(engine, version)
    hits = _rule_hits(engine)
    out = []
    for sample in sorted(ok):
        for tag in VISUAL_TAGS:
            rules_yes = tag in hits.get(sample, ())
            vlm_yes = ok[sample].get(tag, False)
            if rules_yes != vlm_yes:
                out.append((sample, tag, rules_yes, vlm_yes))
    return out


def sample_disagreements(
    items: list[Disagreement], n: int = 40, seed: int = 0
) -> list[Disagreement]:
    """Up to n items, stratified by tag: seeded shuffle per tag, then round-robin over tags."""
    rng = random.Random(seed)
    by_tag: dict[str, list[Disagreement]] = defaultdict(list)
    for item in sorted(items):
        by_tag[item[1]].append(item)
    queues = {tag: rng.sample(by_tag[tag], len(by_tag[tag])) for tag in sorted(by_tag)}
    picked: list[Disagreement] = []
    while len(picked) < n and any(queues.values()):
        for tag in queues:
            if queues[tag] and len(picked) < n:
                picked.append(queues[tag].pop())
    return picked


def overall_agreement(engine: Engine, version: str) -> dict[str, tuple[int, int]]:
    """Per tag (pictures where VLM and rules say the same, ok pictures). No ground truth."""
    ok, _ = _vlm_answers(engine, version)
    hits = _rule_hits(engine)
    return {
        tag: (
            sum((tag in hits.get(s, ())) == a.get(tag, False) for s, a in ok.items()),
            len(ok),
        )
        for tag in VISUAL_TAGS
    }


def load_key(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_disagreements(key: list[dict], judged: Judgements) -> tuple[int, int, int]:
    """(N judged, rules right, VLM right) over the owner's y/n on sampled disagreements."""
    owner = {(tag, sample): a for tag, rows in judged.items() for sample, a in rows}
    n = rules_right = vlm_right = 0
    for k in key:
        answer = owner.get((k["tag"], k["sample"]))
        if answer not in ("y", "n"):
            continue
        n += 1
        rules_right += k["rules_yes"] == (answer == "y")
        vlm_right += k["vlm_yes"] == (answer == "y")
    return n, rules_right, vlm_right
