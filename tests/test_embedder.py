import numpy as np
import pytest
from PIL import Image

from scenario_miner.embedder import ClipEmbedder, HashEmbedder, get_embedder


def test_hash_embedder_shape_and_norm(tmp_path):
    paths = []
    for i, colour in enumerate(("red", "blue")):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (16, 16), colour).save(p)
        paths.append(p)
    emb = HashEmbedder()
    out = emb.embed_images(paths)
    assert out.shape == (2, 512)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(out, emb.embed_images(paths))
    assert not np.array_equal(out[0], out[1])
    text = emb.embed_text("hello")
    assert text.shape == (512,)
    assert np.array_equal(text, emb.embed_text("hello"))


def test_get_embedder_hash():
    assert isinstance(get_embedder("hash"), HashEmbedder)
    with pytest.raises(ValueError):
        get_embedder("nope")


@pytest.mark.clip
def test_clip_red_square(tmp_path):
    red, blue = tmp_path / "red.png", tmp_path / "blue.png"
    Image.new("RGB", (224, 224), (255, 0, 0)).save(red)
    Image.new("RGB", (224, 224), (0, 0, 255)).save(blue)
    emb = ClipEmbedder()
    images = emb.embed_images([red, blue])
    text = emb.embed_text("a photo of a red square")
    assert images.shape == (2, 512) and text.shape == (512,)
    assert images.dtype == np.float32 and text.dtype == np.float32
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-4)
    assert images[0] @ text > images[1] @ text
