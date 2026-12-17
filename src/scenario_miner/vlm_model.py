"""The real vision-language model: a pinned Hugging Face checkpoint on the local GPU.

Imported only through `vlm.get_vlm` and only installed in the `vlm` Compose service (CUDA torch
plus the `vlm` extra). The laptop GPU is a GTX 1650 Ti (4 GB, Turing): fp16 works, bf16 does
not, so the weights load in fp16 (the pinned Qwen3.5-0.8B peaks at about 1.9 GiB, no
quantization needed). Generation is greedy, so the same picture, prompt, weights and libraries
give the same answer.
"""

import os
from pathlib import Path

# transformers would otherwise fetch unpinned compute kernels (code) from the Hub at run time
# and compile them with triton; the built-in PyTorch paths keep the run pinned and offline.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

MAX_NEW_TOKENS = 160  # the 8-key JSON answer is about 100 tokens


class HfVlm:
    """A transformers image-text-to-text model that answers one picture + prompt at a time."""

    def __init__(self, model: str, revision: str, *, max_new_tokens: int = MAX_NEW_TOKENS) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU is visible: run in the `vlm` Compose service (it reserves the GPU)."
            )
        self.name = model
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, revision=revision, dtype=torch.float16, device_map="cuda"
        ).eval()

    def answer(self, image_path: Path, prompt: str) -> str:
        with Image.open(image_path) as file:  # OSError if missing or broken: the run skips it
            image = file.convert("RGB")  # the full 1600x900 picture (about 1,400 image tokens)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,  # Qwen3.5 template: answer directly, no reasoning block
        ).to(self.model.device, dtype=torch.float16)  # pixel values to the fp16 weights
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


def load_vlm(model: str, revision: str) -> HfVlm:
    return HfVlm(model, revision)
