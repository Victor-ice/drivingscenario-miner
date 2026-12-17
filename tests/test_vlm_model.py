"""The transformers-backed VLM. Runs only in the `vlm` image (skipped where transformers is absent).

The model test also needs the GPU and the pinned weights:
    docker compose --profile vlm run --rm vlm pytest -q -m vlm tests/test_vlm_model.py
"""

import inspect
from pathlib import Path

import pytest

pytest.importorskip("transformers")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from scenario_miner.config import Settings  # noqa: E402
from scenario_miner.vlm import PROMPT, VlmModel, get_vlm, parse_answer  # noqa: E402
from scenario_miner.vlm_model import HfVlm, load_vlm  # noqa: E402


def test_hf_vlm_has_the_protocol_shape():
    assert set(inspect.signature(HfVlm.answer).parameters) == {"self", "image_path", "prompt"}
    assert inspect.signature(load_vlm).parameters.keys() == {"model", "revision"}
    assert set(VlmModel.__annotations__) == {"name", "revision"}


@pytest.mark.vlm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_pinned_model_answers_one_picture(tmp_path: Path):
    settings = Settings()
    model: VlmModel = get_vlm(settings)
    assert isinstance(model, HfVlm)
    assert (model.name, model.revision) == (settings.vlm_model, settings.vlm_revision)
    picture = tmp_path / "grey.jpg"
    Image.new("RGB", (1600, 900), (90, 90, 90)).save(picture)
    raw = model.answer(picture, PROMPT)
    assert parse_answer(raw) is not None, raw
