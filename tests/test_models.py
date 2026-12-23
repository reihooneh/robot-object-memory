"""Model code paths with RANDOM weights (same architecture, no download)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_dinov2_random_weights_shapes_and_region_pooling():
    from objmem.features import DinoV2Extractor
    ex = DinoV2Extractor(image_size=56, pooling="mean", pretrained=False, device="cpu")
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    v = ex.embed([img])
    assert v.shape == (1, ex.model.config.hidden_size)
    cls, grid = ex.tokens([img])[0]
    th, tw = ex._target_hw(60, 80)
    assert grid.shape[:2] == (th // 14, tw // 14)
    whole, regs = ex.embed_with_regions(img, [(0, 0, 80, 60), (0, 0, 40, 30)])
    assert np.allclose(regs[0], whole, atol=1e-5)  # full-image region == mean pooling
    assert np.allclose(np.linalg.norm(regs, axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        DinoV2Extractor(pooling="cls", region_method="pool", pretrained=False)


def test_vlad_random_weights():
    from objmem.features import VLADExtractor
    ex = VLADExtractor(k=4, image_size=56, pretrained=False, device="cpu")
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (56, 56, 3), dtype=np.uint8) for _ in range(3)]
    ex.fit(imgs)
    v = ex.embed(imgs)
    assert v.shape == (3, 4 * ex.dino.model.config.hidden_size)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
