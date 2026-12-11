"""Build demo/index.html, a web page that runs my trained networks in the browser.

Example:  python make_demo.py
          python make_demo.py --main-only    (only the three main models, so the page is much smaller)

It reads the trained models and puts their weights into demo/template.html together with test images and the
mean training image. The main models are runs/rect, runs/random and runs/blocks (64-number bottleneck). The other
networks are the seed 0 models in runs_ablation/ (bottleneck of 4, 16 and 256, and the U-Net with skip connections),
so I need to have run run_ablations.sh before I build the full page. The test images come from Fashion-MNIST and from
the three extra test sets (MNIST digits, photo patches, faces). The result is one file with no other dependencies,
so I can open it by double clicking it, and nothing needs to be installed.
Run this again after retraining, so the page uses the new models.
Use --content-only for a page without the <html> wrapper (that is what I publish as a hosted page).
"""
import argparse
import base64
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import load_model
from inpaint.data import (BASE_URL, load_faces, load_fashion_mnist, load_mnist_test, load_natural_patches,
                          train_val_split)
from inpaint.models import InpaintUNet

# I put the weights into the page as one long float16 list, in this order, and the page reads them in the same order
KEYS = ["encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
        "encoder.4.weight", "encoder.4.bias", "encoder.7.weight", "encoder.7.bias",
        "decoder_fc.0.weight", "decoder_fc.0.bias",
        "decoder.0.weight", "decoder.0.bias", "decoder.2.weight", "decoder.2.bias",
        "decoder.4.weight", "decoder.4.bias"]
UNET_KEYS = ["e1.0.weight", "e1.0.bias", "e2.0.weight", "e2.0.bias", "e3.0.weight", "e3.0.bias",
             "to_z.weight", "to_z.bias", "from_z.0.weight", "from_z.0.bias",
             "d1.0.weight", "d1.0.bias", "d2.0.weight", "d2.0.bias", "d3.0.weight", "d3.0.bias"]

# the networks in the page. The first one is the main model, the others are the runs from ablations.py (seed 0)
NETS = [
    # key, label in the page, run folder (with {kind} for the mask type), name in results/ablation_metrics.csv
    ("ae64", "64 numbers (main)", "runs/{kind}", "ae_L64"),
    ("ae4", "4 numbers", "runs_ablation/ae_L4_{kind}_seed0", "ae_L4"),
    ("ae16", "16 numbers", "runs_ablation/ae_L16_{kind}_seed0", "ae_L16"),
    ("ae256", "256 numbers", "runs_ablation/ae_L256_{kind}_seed0", "ae_L256"),
    ("unet64", "U-Net, 64 numbers", "runs_ablation/unet_L64_{kind}_seed0", "unet_L64"),
]
KINDS = ["rect", "random", "blocks"]
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.tobytes()).decode()


def weights_b64(model) -> str:
    sd = model.state_dict()
    keys = UNET_KEYS if isinstance(model, InpaintUNet) else KEYS
    # float16 halves the size of the page. I checked that it changes the PSNR of an image by less than 0.01 dB
    flat = np.concatenate([sd[k].detach().cpu().numpy().astype("<f2").ravel() for k in keys])
    return b64(flat)


def load_labels(root: str = "data") -> np.ndarray:
    path = Path(root) / "t10k-labels-idx1-ubyte.gz"
    if not path.exists():
        print("Downloading test labels ...")
        urllib.request.urlretrieve(BASE_URL + "t10k-labels-idx1-ubyte.gz", path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)  # I skip the first 8 bytes because they are a header


def pack(images, names):
    return [{"name": n, "px": b64(np.round(im * 255).astype(np.uint8))} for im, n in zip(images, names)]


def evenly(n_total: int, n: int = 20):
    # I take images spread over the whole set, so I do not only get the first photo or the first person
    return np.linspace(0, n_total - 1, n).round().astype(int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main-only", action="store_true")
    p.add_argument("--out", default="demo/index.html")
    p.add_argument("--content-only", action="store_true")
    p.add_argument("--data", default="data")
    args = p.parse_args()

    nets = {}
    for key, label, folder, variant in (NETS[:1] if args.main_only else NETS):
        weights, latent = {}, None
        for kind in KINDS:
            trained_kind, model = load_model(folder.format(kind=kind))
            assert trained_kind == kind, f"{folder.format(kind=kind)} was trained on {trained_kind}"
            weights[kind] = weights_b64(model)
            latent = model.latent_dim
        nets[key] = {"label": label, "arch": "unet" if isinstance(model, InpaintUNet) else "ae",
                     "latent": int(latent), "weights": weights}

    # the PSNR that I measured for each model on the 2000 test images, with the mask type it trained on (results/ablation_metrics.csv)
    measured = {}
    csv = Path("results/ablation_metrics.csv")
    if csv.exists():
        df = pd.read_csv(csv)
        df = df[df.seed == 0]
        for key, label, folder, variant in NETS:
            if key not in nets:
                continue
            measured[key] = {}
            for kind in KINDS:
                d = df[(df.variant == variant) & (df.kind == kind)].sort_values("frac_nominal")
                measured[key][kind] = [[int(round(f * 100)), round(float(v), 1)] for f, v in zip(d.frac_nominal, d.psnr_hole)]

    train, _ = train_val_split(load_fashion_mnist("train", args.data))
    mean_image = train.mean(0).astype("<f4")
    test = load_fashion_mnist("test", args.data)
    labels = load_labels(args.data)

    # I take two test images from each of the 10 classes (the first two I find for each)
    fm_idx = [i for cls in range(10) for i in np.where(labels == cls)[0][:2]]
    sets = {"fmnist": {"label": "Fashion-MNIST", "samples": pack(test[fm_idx], [CLASS_NAMES[labels[i]] for i in fm_idx])}}
    if not args.main_only:
        mnist, photos, faces = load_mnist_test(args.data)[:2000], load_natural_patches(), load_faces()
        mi, pi, fi = evenly(len(mnist)), evenly(len(photos)), evenly(len(faces))
        sets["mnist"] = {"label": "MNIST digits", "samples": pack(mnist[mi], ["MNIST digit"] * len(mi))}
        sets["photos"] = {"label": "Photo patches", "samples": pack(photos[pi], ["Photo patch"] * len(pi))}
        sets["faces"] = {"label": "Faces", "samples": pack(faces[fi], ["Face"] * len(fi))}

    data = {"nets": nets, "sets": sets, "measured": measured, "meanImage": b64(mean_image)}
    page = Path("demo/template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    if not args.content_only:
        page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n</head>\n<body>\n'
                + page + "\n</body>\n</html>\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) with networks {list(nets)} and image sets {list(sets)}")


if __name__ == "__main__":
    main()
