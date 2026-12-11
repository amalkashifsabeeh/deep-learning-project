"""Show where the autoencoder fails: the 8 worst test images for each mask type at about 50% missing.

Example:  python failure_cases.py

I use the same test images and masks as evaluate.py.
This writes results/failures_<kind>.png and results/failure_stats.md.
"""
import os
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model, model_predict
from inpaint.baselines import mean_image_fill, telea_fill
from inpaint.data import load_fashion_mnist, train_val_split
from inpaint.masks import KINDS, batch_masks
from inpaint.metrics import hole_mse, psnr_from_mse
from inpaint.plots import plot_recon_grid


def main():
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path("results")
    train, _ = train_val_split(load_fashion_mnist("train"))
    mean_image = train.mean(0)
    test = load_fashion_mnist("test")[:2000]
    lines = ["Hole PSNR (dB) of the autoencoder at about 50% missing, over 2000 test images\n",
             "| Mask type | median | 10th percentile | worst | images below the mean-image baseline |", "|---|---|---|---|---|"]
    for ki, kind in enumerate(KINDS):
        masks = batch_masks(kind, [0.5] * len(test), np.random.default_rng(1000 + 100 * ki + 50))
        _, model = load_model(Path("runs") / kind)
        pred = model_predict(model, test, masks)
        psnr = psnr_from_mse(hole_mse(pred, test, masks))
        base = psnr_from_mse(hole_mse(mean_image_fill(test, masks, mean_image), test, masks))
        worst = np.argsort(psnr)[:8]
        imgs, msks = test[worst], masks[worst]
        labels = [f"{psnr[i]:.1f} dB" for i in worst]
        plot_recon_grid(imgs, msks, [("Telea", telea_fill(imgs, msks)), ("Mean image", mean_image_fill(imgs, msks, mean_image)),
                                     ("Autoencoder", pred[worst])],
                        out / f"failures_{kind}.png", labels, title=f"Worst 8 of 2000 test images, {kind} masks (hole PSNR)")
        lines.append(f"| {kind} | {np.median(psnr):.1f} | {np.percentile(psnr, 10):.1f} | {psnr.min():.1f} | "
                     f"{int((psnr < base).sum())} of {len(test)} ({100 * (psnr < base).mean():.1f}%) |")
    (out / "failure_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
