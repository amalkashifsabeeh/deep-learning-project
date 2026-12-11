import numpy as np

from inpaint.baselines import mean_fill, mean_image_fill, telea_fill
from inpaint.metrics import all_metrics, hole_mse, psnr_from_mse


def _imgs(n=5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 28, 28)).astype(np.float32)
    m = np.zeros((n, 28, 28), bool)
    m[:, 8:16, 8:16] = True
    return x, m


def test_psnr_known_values():
    assert abs(float(psnr_from_mse(0.01)) - 20.0) < 1e-6
    assert abs(float(psnr_from_mse(0.1)) - 10.0) < 1e-6


def test_hole_mse_ignores_visible_pixels():
    x, m = _imgs()
    pred = x.copy()
    pred[~m] += 1.0  # I make it wrong only outside the hole
    assert np.allclose(hole_mse(pred, x, m), 0.0)
    pred2 = x.copy()
    pred2[m] += 0.5
    assert np.allclose(hole_mse(pred2, x, m), 0.25)


def test_baselines_keep_visible_pixels_and_fill_the_hole():
    x, m = _imgs()
    mean_image = x.mean(0)
    for out in (mean_fill(x, m), mean_image_fill(x, m, mean_image), telea_fill(x, m)):
        assert out.shape == x.shape
        assert np.array_equal(out[~m], x[~m])


def test_mean_fill_uses_visible_mean_only():
    x, m = _imgs()
    out = mean_fill(x, m)
    expected = x[0][~m[0]].mean()
    assert np.allclose(out[0][m[0]], expected, atol=1e-6)


def test_perfect_prediction_gives_perfect_scores():
    x, m = _imgs()
    met = all_metrics(x.copy(), x, m)
    assert np.allclose(met["mse_hole"], 0)
    assert np.allclose(met["ssim_full"], 1.0)
    assert (met["psnr_hole"] > 90).all()
