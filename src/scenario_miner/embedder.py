"""Image/text embedders: real CLIP, and a deterministic hash stand-in for tests."""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from scenario_miner.db import EMBEDDING_DIM


class Embedder(Protocol):
    identity: str
    """Names the model; part of the embedding-cache key."""

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        """Return float32, L2-normalised vectors with shape (n, 512)."""
        ...

    def embed_text(self, text: str) -> np.ndarray:
        """Return a float32, L2-normalised vector with shape (512,)."""
        ...


class ClipEmbedder:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        import open_clip
        import torch

        self.identity = f"{model_name}/{pretrained}"
        self._torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def _normalise(self, features) -> np.ndarray:
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        with self._torch.no_grad():
            batch = self._torch.stack([self.preprocess(_load_rgb(p)) for p in paths])
            return self._normalise(self.model.encode_image(batch))

    def embed_text(self, text: str) -> np.ndarray:
        with self._torch.no_grad():
            return self._normalise(self.model.encode_text(self.tokenizer([text])))[0]


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def _hash_vector(data: bytes, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
    vec = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


class HashEmbedder:
    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim
        self.identity = f"hash-{dim}"

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        if not paths:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([_hash_vector(Path(p).read_bytes(), self.dim) for p in paths])

    def embed_text(self, text: str) -> np.ndarray:
        return _hash_vector(text.encode("utf-8"), self.dim)


def get_embedder(name: str) -> Embedder:
    if name == "clip":
        return ClipEmbedder()
    if name == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedder {name!r}; expected 'clip' or 'hash'")
