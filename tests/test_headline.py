"""I check that the trained weights in runs/ still give the headline numbers from the README.

The first time this downloads Fashion-MNIST (about 30 MB), so I skip the test if there is no internet.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluate import load_model, model_predict
from inpaint.masks import KINDS, batch_masks
from inpaint.metrics import hole_mse, psnr_from_mse

ROOT = Path(__file__).resolve().parents[1]
# hole PSNR at about 50% missing on the first 2000 test images, from results/summary.md (seed 0)
EXPECTED = {"rect": 16.31, "random": 20.16, "blocks": 18.16}


@pytest.fixture(scope="module")
def test_images():
    from inpaint.data import load_fashion_mnist
    try:
        return load_fashion_mnist("test", str(ROOT / "data"))[:2000]
    except Exception as e:  # no internet, so I skip
        pytest.skip(f"could not get Fashion-MNIST: {e}")


@pytest.mark.parametrize("kind", KINDS)
def test_shipped_weights_reproduce_readme_psnr(kind, test_images):
    ki = KINDS.index(kind)
    rng = np.random.default_rng(1000 + 100 * ki + 50)  # the same masks as evaluate.py
    masks = batch_masks(kind, [0.5] * len(test_images), rng)
    _, model = load_model(ROOT / "runs" / kind)
    pred = model_predict(model, test_images, masks)
    psnr = float(psnr_from_mse(hole_mse(pred, test_images, masks)).mean())  # the mean of the PSNR per image, like in evaluate.py
    assert abs(psnr - EXPECTED[kind]) < 0.02


def test_ordering_random_over_blocks_over_rect(test_images):
    got = {}
    for ki, kind in enumerate(KINDS):
        rng = np.random.default_rng(1000 + 100 * ki + 50)
        masks = batch_masks(kind, [0.5] * len(test_images), rng)
        _, model = load_model(ROOT / "runs" / kind)
        got[kind] = float(psnr_from_mse(hole_mse(model_predict(model, test_images, masks), test_images, masks)).mean())
    assert got["random"] > got["blocks"] > got["rect"]
