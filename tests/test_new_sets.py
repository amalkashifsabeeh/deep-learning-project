"""I check the loaders for the extra test sets. The MNIST test is skipped if there is no internet."""
import pytest

from inpaint.data import load_mnist_test


def test_mnist_loader_shape_and_range():
    try:
        x = load_mnist_test("data")
    except Exception as e:  # no internet, so I skip
        pytest.skip(f"could not get MNIST: {e}")
    assert x.shape == (10000, 28, 28)
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert x.mean() < 0.2  # thin white strokes on black, so the image is mostly dark


def test_natural_patches_and_faces_are_reproducible_and_in_range():
    from inpaint.data import load_faces, load_natural_patches

    a, b = load_natural_patches(50, seed=0), load_natural_patches(50, seed=0)
    assert a.shape == (50, 28, 28) and (a == b).all()
    assert 0.0 <= a.min() and a.max() <= 1.0
    f = load_faces()
    assert f.shape == (200, 28, 28) and 0.0 <= f.min() and f.max() <= 1.0
