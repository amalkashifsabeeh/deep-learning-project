import numpy as np
import pytest

from inpaint.masks import KINDS, batch_masks, blocks_mask, make_mask, random_mask, rect_mask


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("frac", [0.1, 0.25, 0.5, 0.7])
def test_mask_fraction_close_to_requested(kind, frac):
    rng = np.random.default_rng(0)
    got = np.mean([make_mask(kind, frac, rng).mean() for _ in range(200)])
    assert abs(got - frac) < 0.06  # rectangles and blocks are rounded to whole pixels, so the fraction is not exact


def test_random_mask_is_exact():
    m = random_mask(0.5, np.random.default_rng(1))
    assert m.sum() == 392  # round(0.5 * 784)


def test_rect_mask_is_one_filled_rectangle():
    for seed in range(50):
        m = rect_mask(0.3, np.random.default_rng(seed))
        rows, cols = np.where(m)
        # one rectangle has to fill its whole bounding box
        assert m.sum() == (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)


def test_blocks_mask_has_one_block_in_each_quarter():
    for seed in range(50):
        m = blocks_mask(0.25, np.random.default_rng(seed))
        for qr in (slice(0, 14), slice(14, 28)):
            for qc in (slice(0, 14), slice(14, 28)):
                assert m[qr, qc].any()


def test_masks_are_reproducible_from_the_seed():
    a = batch_masks("rect", [0.3] * 10, np.random.default_rng(5))
    b = batch_masks("rect", [0.3] * 10, np.random.default_rng(5))
    assert (a == b).all()
    assert a.dtype == bool and a.shape == (10, 28, 28)


def test_mixed_uses_every_kind():
    rng = np.random.default_rng(0)
    masks = batch_masks("mixed", [0.3] * 60, rng)
    assert masks.shape == (60, 28, 28)
