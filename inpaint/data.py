"""Loading Fashion-MNIST.

I download the raw files straight from the dataset's GitHub repo, so I do not need any extra library.
"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {"train": "train-images-idx3-ubyte.gz", "test": "t10k-images-idx3-ubyte.gz"}
EXPECTED_N = {"train": 60000, "test": 10000}


def load_fashion_mnist(split: str, root: str = "data") -> np.ndarray:
    """Return the images as an array of shape (N, 28, 28), with pixel values between 0 and 1."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / FILES[split]
    if not path.exists():
        print(f"Downloading {FILES[split]} ...")
        urllib.request.urlretrieve(BASE_URL + FILES[split], path)
    with gzip.open(path, "rb") as f:
        # the first 16 bytes of the file are a header, not pixels, so I skip them
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    images = raw.reshape(-1, 28, 28)
    # I check the size so a broken download fails right away instead of giving odd results later
    assert images.shape[0] == EXPECTED_N[split], f"unexpected {split} size {images.shape}"
    return images.astype(np.float32) / 255.0


def train_val_split(images: np.ndarray, n_val: int = 5000):
    """I hold out the last n_val training images for validation.

    The test set stays untouched until the final evaluation.
    """
    return images[:-n_val], images[-n_val:]


# I only use MNIST digits as an extra test set, to see what happens on a different kind of image. The models never train on it.
MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/t10k-images-idx3-ubyte.gz"


def load_mnist_test(root: str = "data") -> np.ndarray:
    """The 10,000 MNIST test digits as (N, 28, 28), values between 0 and 1."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "mnist-t10k-images-idx3-ubyte.gz"
    if not path.exists():
        print("Downloading MNIST test images ...")  # about 8 MB, only the first time
        urllib.request.urlretrieve(MNIST_URL, path)
    with gzip.open(path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    images = raw.reshape(-1, 28, 28)
    assert images.shape[0] == 10000, f"unexpected MNIST size {images.shape}"
    return images.astype(np.float32) / 255.0


# these photographs come with scikit-image, so nothing needs to be downloaded. I only use them as test data.
PHOTO_NAMES = ["camera", "coins", "moon", "astronaut", "chelsea", "coffee", "rocket", "hubble_deep_field", "immunohistochemistry",
               "retina", "cell", "clock", "brick", "grass", "gravel"]


def load_natural_patches(n: int = 2000, seed: int = 0) -> np.ndarray:
    """n grayscale 28 by 28 crops of natural photographs, shape (n, 28, 28), values between 0 and 1.

    Each crop is a square window of 56, 112 or 224 pixels at a random place, shrunk to 28 by 28, so there is a mix of
    fine texture and larger structure. They come from only 15 photographs, so they are not independent of each other.
    """
    from skimage import color, data, transform

    photos = []
    for name in PHOTO_NAMES:
        img = np.asarray(getattr(data, name)()).astype(np.float32)
        if img.ndim == 3:  # I turn colour photos into grayscale, like Fashion-MNIST
            img = color.rgb2gray(img[..., :3] / 255.0)
        else:
            img = img / 255.0
        photos.append(img.astype(np.float32))
    rng = np.random.default_rng(seed)
    out = np.empty((n, 28, 28), np.float32)
    for i in range(n):
        img = photos[rng.integers(len(photos))]
        size = int(rng.choice([56, 112, 224]))
        size = min(size, min(img.shape))  # a few of the photos are smaller than 224 pixels
        r, c = rng.integers(0, img.shape[0] - size + 1), rng.integers(0, img.shape[1] - size + 1)
        out[i] = transform.resize(img[r:r + size, c:c + size], (28, 28), anti_aliasing=True)
    return np.clip(out, 0.0, 1.0)


def load_faces() -> np.ndarray:
    """The 200 face crops that come with scikit-image (25 by 25 pixels), resized to (200, 28, 28)."""
    from skimage import data, transform

    faces = np.asarray(data.lfw_subset(), dtype=np.float32)
    return np.clip(np.stack([transform.resize(f, (28, 28), anti_aliasing=False) for f in faces]), 0.0, 1.0).astype(np.float32)
