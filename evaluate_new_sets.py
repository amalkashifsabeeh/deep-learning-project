"""Score the trained models on four test sets that my earlier results do not use.

Example:  python evaluate_new_sets.py

  fmnist_unseen   : Fashion-MNIST test images 2000 to 9999. evaluate.py only scores the first 2000, so I have never used
                    these 8000 for any number. It is the same kind of data as the training images.
  mnist_digits    : 2000 MNIST handwritten digits, a different kind of image (thin white strokes on black).
  natural_patches : 2000 grayscale 28 by 28 crops of 15 natural photographs that come with scikit-image. They are not
                    independent, because there are only 15 photos.
  faces           : the 200 face crops in scikit-image (lfw_subset), resized to 28 by 28.

The models were only trained on clothing. I use new random seeds for the masks, so they are not the same masks as in
evaluate.py. For each mask type I score the matching model for the 3 training seeds (the ones seeds.py uses), and I
report the mean of the PSNR per image on the missing pixels.
This writes results/new_sets_metrics.csv, results/new_sets_summary.md, results/new_sets_counts.md, results/new_sets_psnr.png
and the example pictures results/{mnist,natural,faces}_samples_rect.png.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import load_model, model_predict
from inpaint.baselines import mean_fill, mean_image_fill, telea_fill
from inpaint.data import load_faces, load_fashion_mnist, load_mnist_test, load_natural_patches, train_val_split
from inpaint.masks import KINDS, batch_masks
from inpaint.metrics import hole_mse, psnr_from_mse
from inpaint.plots import plot_recon_grid

FRACS = [0.1, 0.25, 0.5, 0.7]


def run_dir(kind, seed):
    return Path("runs") / (kind if seed == 0 else f"{kind}_seed{seed}")


def main():
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path("results")
    train, _ = train_val_split(load_fashion_mnist("train"))
    mean_image = train.mean(0)  # from the clothing training images only
    sets = {"fmnist_unseen": load_fashion_mnist("test")[2000:],
            "mnist_digits": load_mnist_test()[:2000],
            "natural_patches": load_natural_patches(2000), "faces": load_faces()}
    models = {(k, s): load_model(run_dir(k, s))[1] for k in KINDS for s in (0, 1, 2) if (run_dir(k, s) / "model.pt").exists()}
    print(f"{len(models)} models, sets: { {k: len(v) for k, v in sets.items()} }")

    rows = []
    for si, (sname, imgs) in enumerate(sets.items()):
        for ki, kind in enumerate(KINDS):
            for frac in FRACS:
                # I use generator seeds from 5000 up here, and evaluate.py uses 1000 up, so the masks are different
                rng = np.random.default_rng(5000 + 1000 * si + 100 * ki + int(round(frac * 100)))
                masks = batch_masks(kind, [frac] * len(imgs), rng)
                base = {"Telea": telea_fill(imgs, masks), "Mean image": mean_image_fill(imgs, masks, mean_image),
                        "Visible mean": mean_fill(imgs, masks)}
                for name, pred in base.items():
                    rows.append({"set": sname, "kind": kind, "frac": frac, "method": name, "seed": -1,
                                 "psnr_hole": float(psnr_from_mse(hole_mse(pred, imgs, masks)).mean())})
                for (k, s), m in models.items():
                    if k == kind:  # I only score the model that was trained on this mask type
                        pred = model_predict(m, imgs, masks)
                        rows.append({"set": sname, "kind": kind, "frac": frac, "method": "Autoencoder", "seed": s,
                                     "psnr_hole": float(psnr_from_mse(hole_mse(pred, imgs, masks)).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "new_sets_metrics.csv", index=False)
    g = df.groupby(["set", "kind", "frac", "method"]).psnr_hole.agg(["mean", "std"]).reset_index()

    order = ["Autoencoder", "Telea", "Mean image", "Visible mean"]
    lines = ["Hole PSNR in dB, mean of per-image PSNR. Autoencoder: mean +/- std over 3 training seeds.\n"]
    for sname, imgs in sets.items():
        for frac in FRACS:
            lines += [f"\n### {sname} ({len(imgs)} images), {int(frac * 100)}% missing\n",
                      "| Mask type | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
            for kind in KINDS:
                cells = []
                for meth in order:
                    r = g[(g.set == sname) & (g.kind == kind) & np.isclose(g.frac, frac) & (g.method == meth)].iloc[0]
                    cells.append(f"{r['mean']:.2f} +/- {r['std']:.2f}" if meth == "Autoencoder" else f"{r['mean']:.2f}")
                lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    (out / "new_sets_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if "50% missing" in l or l.startswith("|")))

    # I count in how many of the 12 settings (3 mask types, 4 shares) the autoencoder is ahead of each baseline
    # (mean over the 3 seeds), and how big the gap is. These are the counts in the write-up table.
    cl = ["| Test set | Autoencoder vs Telea | Gap to Telea (dB) | Autoencoder vs visible mean | Gap to visible mean (dB) |", "|---|---|---|---|---|"]
    for sname in g.set.unique():
        gs = g[g.set == sname]
        cells = []
        for meth in ["Telea", "Visible mean"]:
            a = gs[gs.method == "Autoencoder"].set_index(["kind", "frac"])["mean"]
            b = gs[gs.method == meth].set_index(["kind", "frac"])["mean"]
            d = (a - b.reindex(a.index)).dropna()
            ahead = int((d > 0).sum())
            cells += [f"ahead in {ahead}, behind in {len(d) - ahead}", f"{d.abs().min():.1f} to {d.abs().max():.1f}"]
        cl.append(f"| {sname} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    (out / "new_sets_counts.md").write_text("\n".join(cl) + "\n")
    print("\n".join(cl))

    # in the figure I show the PSNR at about 50% missing, one panel per test set
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    axes = axes.ravel()
    ref = pd.read_csv(out / "metrics.csv")
    ref = ref[(ref.frac_nominal == 0.5)]
    titles = {"first2000": "Fashion-MNIST, first 2000 test images (earlier results)",
              "fmnist_unseen": "Fashion-MNIST, 8000 unseen test images", "mnist_digits": "MNIST digits (never seen in training)",
              "natural_patches": "Natural photo patches (2000, from 15 photos)", "faces": "Face crops (200)"}
    colors = {"Autoencoder": "C0", "Telea": "C1", "Mean image": "C2", "Visible mean": "C3"}
    x = np.arange(len(KINDS)); w = 0.2
    for ax, key in zip(axes, titles):
        for i, meth in enumerate(["Autoencoder", "Telea", "Mean image", "Visible mean"]):
            vals = []
            for kind in KINDS:
                if key == "first2000":
                    col = {"Autoencoder": "model:" + kind, "Telea": "telea", "Mean image": "mean_image", "Visible mean": "mean_fill"}[meth]
                    r = ref[(ref.method == col) & (ref.test_kind == kind)]
                    vals.append(r.psnr_hole_mean.iloc[0] if len(r) else np.nan)
                else:
                    vals.append(g[(g.set == key) & (g.kind == kind) & np.isclose(g.frac, 0.5) & (g.method == meth)]["mean"].iloc[0])
            ax.bar(x + (i - 1.5) * w, vals, w, label=meth, color=colors[meth])
        ax.set_xticks(x); ax.set_xticklabels(KINDS); ax.set_title(titles[key], fontsize=9)
    axes[0].set_ylabel("hole PSNR (dB), 50% missing"); axes[3].set_ylabel("hole PSNR (dB), 50% missing"); axes[0].legend(frameon=False, fontsize=8)
    axes[5].axis("off")
    fig.tight_layout(); fig.savefig(out / "new_sets_psnr.png", dpi=160)

    # I show the first 8 images of each of the three other kinds of image, with one rectangle of about 40% hidden,
    # and what each method fills in (the autoencoder is the rect model from the main run, seed 0)
    for sname, fname, title in [("mnist_digits", "mnist", "MNIST digits"), ("natural_patches", "natural", "Natural photo patches"),
                                ("faces", "faces", "Face crops")]:
        imgs = sets[sname][:8]
        masks = batch_masks("rect", [0.4] * len(imgs), np.random.default_rng(9000))
        plot_recon_grid(imgs, masks, [("Telea", telea_fill(imgs, masks)), ("Visible mean", mean_fill(imgs, masks)),
                                      ("Autoencoder (trained on clothing)", model_predict(models[("rect", 0)], imgs, masks))],
                        out / f"{fname}_samples_rect.png", [""] * len(imgs),
                        title=f"{title}, one rectangle about 40% missing, model trained on clothing only")


if __name__ == "__main__":
    main()
