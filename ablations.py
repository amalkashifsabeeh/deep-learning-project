"""Score the extra models (other bottleneck sizes, and the U-Net) on the same test images and masks as evaluate.py.

Example:  python ablations.py

I read the main models from runs/ (bottleneck of 64) and the others from runs_ablation/ (run_ablations.sh trains them).
This writes results/ablation_metrics.csv, results/ablation_summary.md and results/ablation_psnr.png.
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import load_model, model_predict
from inpaint.data import load_fashion_mnist
from inpaint.masks import KINDS, batch_masks
from inpaint.metrics import hole_mse, psnr_from_mse
from inpaint.plots import KIND_TITLE, _style


def find_runs():
    """I collect (variant name, kind, seed, run directory) for every trained model I can find."""
    found = []
    for k in KINDS:
        for s in (0, 1, 2):
            d = Path("runs") / (k if s == 0 else f"{k}_seed{s}")
            if (d / "model.pt").exists():
                found.append(("ae_L64", k, s, d))
    for d in sorted(Path("runs_ablation").glob("*/model.pt")):
        name, kind, seed = d.parent.name.rsplit("_", 2)  # for example ae_L16, rect, seed1
        found.append((name, kind, int(seed.replace("seed", "")), d.parent))
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_eval", type=int, default=2000)
    p.add_argument("--fracs", nargs="+", type=float, default=[0.1, 0.25, 0.5, 0.7])
    p.add_argument("--out", default="results")
    p.add_argument("--data", default="data")
    args = p.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(args.out)
    test = load_fashion_mnist("test", args.data)[: args.n_eval]

    runs = find_runs()
    models = {(v, k, s): load_model(d)[1] for v, k, s, d in runs}
    rows = []
    for ki, kind in enumerate(KINDS):
        for frac in args.fracs:
            # I use the same generator seed as evaluate.py, so the masks are the same as in the main results
            rng = np.random.default_rng(1000 + 100 * ki + int(round(frac * 100)))
            masks = batch_masks(kind, [frac] * len(test), rng)
            for (v, k, s), m in models.items():
                if k != kind:
                    continue
                pred = model_predict(m, test, masks)
                mse = hole_mse(pred, test, masks)
                rows.append({"variant": v, "kind": kind, "seed": s, "frac_nominal": frac,
                             "frac_achieved": float(masks.mean()), "psnr_hole": float(psnr_from_mse(mse).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "ablation_metrics.csv", index=False)

    g = df.groupby(["variant", "kind", "frac_nominal"]).psnr_hole.agg(["mean", "std", "count"]).reset_index()
    order = ["ae_L4", "ae_L16", "ae_L64", "ae_L256", "unet_L64"]
    order = [o for o in order if o in set(g.variant)]
    lines = ["Hole PSNR in dB, mean of per-image PSNR (mean +/- std over 3 seeds), at the nominal fraction missing\n"]
    for frac in args.fracs:
        lines += [f"\n### {int(frac * 100)}% missing\n", "| Mask type | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        for kind in KINDS:
            cells = []
            for v in order:
                r = g[(g.variant == v) & (g.kind == kind) & np.isclose(g.frac_nominal, frac)]
                cells.append("n/a" if r.empty else f"{r['mean'].iloc[0]:.2f} +/- {np.nan_to_num(r['std'].iloc[0]):.2f} (n={int(r['count'].iloc[0])})")
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    (out / "ablation_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # on the left I plot the bottleneck size at 50% missing, on the right the plain autoencoder against the U-Net for all fractions
    ax = axes[0]
    sizes = [("ae_L4", 4), ("ae_L16", 16), ("ae_L64", 64), ("ae_L256", 256)]
    colors = {k: f"C{i}" for i, k in enumerate(KINDS)}  # I use one colour per mask type in both panels
    for kind in KINDS:
        xs, ys, es = [], [], []
        for v, L in sizes:
            r = g[(g.variant == v) & (g.kind == kind) & np.isclose(g.frac_nominal, 0.5)]
            if len(r):
                xs.append(L); ys.append(r["mean"].iloc[0]); es.append(np.nan_to_num(r["std"].iloc[0]))
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, color=colors[kind], label=KIND_TITLE.get(kind, kind))
    ax.set_xscale("log", base=2); ax.set_xticks([4, 16, 64, 256]); ax.set_xticklabels(["4", "16", "64", "256"])
    ax.set_xlabel("bottleneck size (numbers)"); ax.set_ylabel("hole PSNR (dB)"); ax.set_title("Bottleneck size, 50% missing")
    ax.legend(frameon=False)
    ax = axes[1]
    for kind in KINDS:
        for v, ls in (("ae_L64", "--"), ("unet_L64", "-")):
            r = g[(g.variant == v) & (g.kind == kind)].sort_values("frac_nominal")
            if len(r):
                ax.plot(r.frac_nominal * 100, r["mean"], ls, marker="o", ms=3, color=colors[kind],
                        label=f"{KIND_TITLE.get(kind, kind)}, {'U-Net' if v.startswith('unet') else 'autoencoder'}")
    ax.set_xlabel("% missing"); ax.set_ylabel("hole PSNR (dB)"); ax.set_title("Skip connections (solid) vs plain (dashed)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    ax.set_ylim(14.5, 23.5)
    fig.tight_layout()
    fig.savefig(out / "ablation_psnr.png", dpi=160)
    print("wrote results/ablation_*")


if __name__ == "__main__":
    main()
