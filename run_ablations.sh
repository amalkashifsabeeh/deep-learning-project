#!/bin/bash
# Trains the extra models: bottlenecks of 4, 16 and 256 (the main model in runs/ has 64) and a U-Net with skip connections.
# 3 seeds and 3 mask types for each, so 36 runs. On a 2-core CPU this takes about an hour. Optional.
# bash run_ablations.sh quick uses 10000 images and 3 epochs, and takes about 5 minutes.
set -e
EXTRA=""
OUT=runs_ablation
# the quick runs go into their own folder, so they cannot overwrite the full-size weights
if [ "$1" == "quick" ]; then EXTRA="--quick"; OUT=runs_ablation_quick; fi
for s in 0 1 2; do
  for k in rect random blocks; do
    for L in 4 16 256; do
      python train.py --kind $k --latent $L --seed $s $EXTRA --out $OUT/ae_L${L}_${k}_seed${s}
    done
    python train.py --kind $k --arch unet --latent 64 --seed $s $EXTRA --out $OUT/unet_L64_${k}_seed${s}
  done
done
