# Image inpainting: how do the amount and type of missing information affect reconstruction?

**Read this first.** This is my Deep Learning course project. I train a small convolutional autoencoder
(PyTorch) to fill in missing pixels of Fashion-MNIST images. I want to know how reconstruction changes when
more of the image is missing (10 to 70%) and when the missing part has a different shape (one rectangle,
scattered random pixels, or four blocks). I compare the autoencoder against simple baselines that do not learn.

- Screen recording (progress demo): https://www.loom.com/share/7dcc8c4e09ac470b972f1083d9768f37
- Write-up (the long, readable version of this project): [WRITEUP.md](WRITEUP.md)
- Try it yourself: open `demo/index.html` in a browser (double click it, nothing to install). Pick an image, draw over it, and see what each trained model guesses.
- Status: complete. Pipeline, evaluation, tests, seed comparison, bottleneck-size study, U-Net comparison, failure cases and the interactive demo all work end to end.

## Reproduce the headline result (5 minutes, no GPU)

```bash
git clone https://github.com/amalkashifsabeeh/deep-learning-project
cd deep-learning-project
python3 -m venv .venv && source .venv/bin/activate    # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                     # 35 tests, about 10 to 30 seconds; the last 4 reproduce the headline numbers from the shipped weights
python evaluate.py            # prints the headline table, writes results/
python train.py --kind rect --quick     # small-scale retrain: 10,000 images, 3 epochs, about 10 to 30 seconds
```

**Headline result** (the main models, trained with seed 0; the means over 3 seeds are 16.3, 20.1 and 18.1 dB): at about 50% of the image missing, the autoencoder's PSNR on the missing pixels is
**16.3 dB (one rectangle), 20.2 dB (random pixels), 18.2 dB (four blocks)**, against 11.0, 15.7 and 13.1 dB for classical Telea inpainting.
`pytest` checks these three numbers to within 0.02 dB, using the trained weights in `runs/`.

**What things cost.** Everything runs on a CPU. No GPU and no paid service is needed, so the money cost is zero.

| What | Time (measured on a 2-core cloud CPU) | Notes |
|---|---|---|
| `pytest -q` | 10 to 30 seconds (5 s on the cloud CPU, 30 s on my MacBook Air) | the first run also downloads Fashion-MNIST (about 30 MB) |
| `python evaluate.py` | under 1 minute | scores the shipped weights |
| `python train.py --kind rect --quick` | 10 to 30 seconds (8 s on the cloud CPU, 22 s on my MacBook Air) | 10,000 training images, 3 epochs. Reaches about 0.048 validation hole-MSE (full run: 0.030) |
| `python train.py --kind rect --epochs 12` | about 1.6 minutes | the full run behind the headline numbers, per mask type. On my MacBook the same run took about 10 minutes |
| `python evaluate_new_sets.py` | 1 to 3 minutes | the four extra test sets |
| `bash run_seeds.sh` | about 10 to 60 minutes | 6 more full runs for the seed comparison |
| `bash run_ablations.sh` | about 1 hour | 36 runs for the bottleneck and U-Net study. `bash run_ablations.sh quick` (3 epochs, 10,000 images, written to `runs_ablation_quick/`) takes about 5 minutes |

**Data.** Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017, Zalando Research, MIT licence): 60,000 training and 10,000 test grayscale 28 by 28 images.
`inpaint/data.py` downloads the two raw files from the dataset's own GitHub repository into `data/` on the first run, and checks their size.
The last 5,000 training images are my validation set. The test set is only used in the evaluation scripts.

**Trained weights.** They are in the repo (`runs/<kind>/model.pt`, 0.7 MB each, 179k parameters), together with the other seeds, so no download is needed.
The weights for the bottleneck and U-Net study are in `runs_ablation/`.

## Where to look (2 minutes)

| If you want to see | Open |
|---|---|
| An interactive version of the project | `demo/index.html` (open it in a browser) |
| The main result | `results/degradation_psnr_hole.png` |
| What the outputs look like | `results/recon_rect.png`, `results/recon_random.png`, `results/recon_blocks.png` |
| The training curves | `runs/rect/loss_curve.png` (also `random` and `blocks`) |
| The numbers behind the plots | `results/summary.md` and `results/metrics.csv` |
| Where the model fails | `results/failures_rect.png`, `results/failures_random.png`, `results/failures_blocks.png`, `results/failure_stats.md` |
| Bottleneck size and skip connections | `results/ablation_psnr.png`, `results/ablation_summary.md` |
| Train on one mask type, test on another | `results/cross_mask_generalisation.png` |
| How much training randomness matters | `results/seeds_summary.md`, `results/degradation_psnr_hole_seeds.png` |
| My bug checks | `results/sanity.txt` |

## Main result so far

This is PSNR on the missing pixels only (in dB, higher is better). I used 2000 held-out test images, and every
method sees the same masks. The last column is the autoencoder trained on that same mask type.

| Mask type | % missing | Visible-pixel mean | Mean image | Telea | Autoencoder (matched) |
|---|---|---|---|---|---|
| rect | 10 | 10.13 | 10.57 | 15.16 | 19.64 |
| rect | 25 | 9.33 | 10.31 | 12.73 | 17.41 |
| rect | 50 | 8.76 | 10.26 | 10.97 | 16.31 |
| rect | 69 | 8.53 | 10.43 | 10.23 | 15.17 |
| random | 10 | 10.24 | 10.98 | 17.06 | 21.01 |
| random | 25 | 10.23 | 10.98 | 16.37 | 20.67 |
| random | 50 | 10.22 | 10.98 | 15.72 | 20.16 |
| random | 70 | 10.21 | 10.98 | 15.18 | 19.17 |
| blocks | 8 | 10.57 | 10.87 | 16.13 | 20.79 |
| blocks | 25 | 10.36 | 10.48 | 14.18 | 19.18 |
| blocks | 51 | 10.04 | 10.49 | 13.09 | 18.16 |
| blocks | 73 | 9.84 | 10.67 | 12.50 | 17.29 |

What I take from this so far:
- The autoencoder beats every baseline at all 12 settings.
- Quality gets worse gradually as more is missing. I do not see a sharp drop at the levels I tested.
- At about 50% missing, random holes are the easiest and one rectangle is the hardest. My guess is that scattered holes leave some nearby context everywhere, while a rectangle removes it completely. I have not tested this yet.
- Going from one mask type to another is not symmetric. The model trained on random pixels does no better than the mean image baseline on rectangles (about 10 dB), but the model trained on blocks does well on random holes (about 18 dB).

Things to be careful about: the shaded bands in the main plot (95% over test images) do not include the variation between
training runs, which I measure in the next section. The block masks are 8 to 73% missing, not exactly 10 to 70%, so the
plots use the fraction I actually got.

## How much does training randomness matter?

I trained each model with 3 different seeds (0, 1 and 2) and scored all of them on the same test images and masks.
The table shows the autoencoder as the mean and standard deviation over the 3 seeds, with the lowest and highest seed in brackets.
I ran all 3 seeds on my MacBook. Seed 0 is the same run as in the table above.

| Mask type | % missing | Mean image | Telea | Autoencoder |
|---|---|---|---|---|
| rect | 10 | 10.57 | 15.16 | 19.62 +/- 0.05 (19.56 to 19.66) |
| rect | 25 | 10.31 | 12.73 | 17.30 +/- 0.12 (17.17 to 17.41) |
| rect | 50 | 10.26 | 10.97 | 16.26 +/- 0.08 (16.17 to 16.31) |
| rect | 69 | 10.43 | 10.23 | 15.14 +/- 0.04 (15.10 to 15.17) |
| random | 10 | 10.98 | 17.06 | 20.96 +/- 0.15 (20.79 to 21.08) |
| random | 25 | 10.98 | 16.37 | 20.61 +/- 0.15 (20.44 to 20.74) |
| random | 50 | 10.98 | 15.72 | 20.11 +/- 0.14 (19.94 to 20.22) |
| random | 70 | 10.98 | 15.18 | 19.16 +/- 0.12 (19.03 to 19.27) |
| blocks | 8 | 10.87 | 16.13 | 20.88 +/- 0.11 (20.79 to 21.00) |
| blocks | 25 | 10.48 | 14.18 | 19.22 +/- 0.04 (19.18 to 19.26) |
| blocks | 51 | 10.49 | 13.09 | 18.13 +/- 0.04 (18.09 to 18.16) |
| blocks | 73 | 10.67 | 12.50 | 17.23 +/- 0.07 (17.15 to 17.29) |

- seed 0: random 20.16 > blocks 18.16 > rect 16.31: yes
- seed 1: random 20.22 > blocks 18.14 > rect 16.17: yes
- seed 2: random 19.94 > blocks 18.09 > rect 16.29: yes

What I take from this:
- The seeds barely move the results. The standard deviation is between 0.04 and 0.15 dB, and the largest spread is for random pixels.
- The order random > blocks > rectangle at about 50% missing holds in all 3 seeds. The gaps between mask types are about 2 dB, which is roughly ten times the largest spread between seeds, so this is not training noise.
- The autoencoder stays well above both baselines in every seed, so the main result does not depend on a lucky run.
- With only 3 seeds the standard deviation itself is rough, so I treat it as a size estimate and not as a precise number.

## Bottleneck size and skip connections

I trained the autoencoder with bottlenecks of 4, 16 and 256 numbers (the main model has 64), and a U-Net version with skip connections (`InpaintUNet` in `inpaint/models.py`).
That is 36 more models: 3 seeds, 3 mask types, 4 variants. `bash run_ablations.sh` trains them into `runs_ablation/`, and `python ablations.py` scores them on the same masks as `evaluate.py`.
Hole PSNR at about 50% missing, mean of 3 seeds (all standard deviations are at most 0.14 dB):

| Mask type | 4 | 16 | 64 (main) | 256 | U-Net (64) |
|---|---|---|---|---|---|
| rect | 15.15 | 15.75 | 16.26 | 16.10 | 16.13 |
| random | 17.33 | 19.00 | 20.11 | 19.87 | 20.82 |
| blocks | 16.32 | 17.41 | 18.13 | 17.99 | 18.13 |

- A bigger bottleneck helps up to 64 numbers. 256 is 0.1 to 0.25 dB lower than 64 for every mask type. I suspect under-training (same 12 epochs, 3 times more parameters) but I did not check.
- Skip connections help for random pixels (+0.7 dB at 50% missing, positive in all 3 seeds) and do nothing for rectangles and blocks.
- The write-up has the full discussion, including what I did not test: [WRITEUP.md](WRITEUP.md).

## More test sets

`python evaluate_new_sets.py` (1 to 3 minutes) scores the shipped models on four test sets that the main results never used, with new random masks:
8,000 Fashion-MNIST test images (numbers 2000 to 9999), 2,000 MNIST digits (downloaded from the `fgnt/mnist` repository on GitHub the first time), 2,000 grayscale patches of 15 natural photographs and 200 face crops (both ship inside scikit-image, so no download).
Hole PSNR at about 50% missing, autoencoder (mean of 3 seeds) against Telea:

| Test set | rect | random | blocks |
|---|---|---|---|
| Fashion-MNIST, 8000 unseen images | 16.1 vs 10.9 | 20.0 vs 15.7 | 18.0 vs 13.0 |
| MNIST digits | 8.7 vs 9.1 | 15.0 vs 15.0 | 11.8 vs 12.4 |
| Natural photo patches | 17.9 vs 23.8 | 18.9 vs 27.4 | 18.7 vs 25.0 |
| Face crops | 16.5 vs 21.1 | 19.7 vs 26.2 | 18.0 vs 23.0 |

The result holds on unseen clothing. On the three other kinds of image the clothing-trained model is worse than Telea in 35 of 36 settings. Details are in [WRITEUP.md](WRITEUP.md). The script also counts in how many of the 12 settings the autoencoder is ahead of Telea and of the visible mean fill (`results/new_sets_counts.md`). Output: `results/new_sets_*.{csv,md,png}` and `results/*_samples_rect.png`.

## Where it fails

`python failure_cases.py` writes the 8 worst test images for each mask type at about 50% missing. With one rectangle the autoencoder sometimes invents a plausible but wrong garment (30 of 2000 images, 1.5%, score below the average-image baseline).
With random pixels the worst cases are fine textures (dots, stripes) that come back smoothed. The images are in `results/failures_*.png`.

## Interactive demo

`demo/index.html` is a single web page that runs my trained networks in the browser. I pick one of 20 images, hide pixels
by dragging over the second image or by choosing a shape and a share, and see two simple fills (the mean image and the mean
of the visible pixels) next to the network, with the PSNR on the hidden pixels. I can also switch which model fills the hole.
For example, a rectangle with the model trained on random pixels shows the cross-mask gap from the results above.

It also has the newer runs:
- **Bottleneck and skip connections:** I can switch between the autoencoders with a bottleneck of 4, 16, 64 (the main one)
  and 256 numbers, and the U-Net. These are the seed 0 models in `runs_ablation/`, and the page shows the PSNR I measured
  for each one on 2000 test images.
- **Other kinds of image:** I can pick the images from Fashion-MNIST, MNIST digits, photo patches or faces. The models never
  trained on the last three, so this is where the failures from the write-up show up.

- To open it, double click `demo/index.html`. It needs no install and no internet connection (the fonts fall back to system fonts). The page is about 9 MB, because it holds the weights of 15 networks (stored as float16).
- After I retrain, I rebuild it with `python make_demo.py`, which takes a few seconds. `python make_demo.py --main-only` makes the small version (1.5 MB) with only the three main models and Fashion-MNIST images.
- I checked the in-browser networks against PyTorch on 90 image and mask combinations (all 15 models, 6 each). The largest difference in a pixel is 0.003 and in the PSNR of one image 0.008 dB, which comes from storing the weights as float16.
- The Telea baseline is not in the demo, because it comes from OpenCV. The demo compares against the mean image fill and the visible mean fill.

## How to run it

You need Python 3.9 or newer and an internet connection for the first run (it downloads Fashion-MNIST, about 30 MB).
No GPU is needed. I ran everything on a MacBook CPU.

### 1. Set up (once, about 5 minutes)

Open a terminal in this folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

After the second line the terminal line starts with `(.venv)`. PyTorch is a large download, so the last line can take a few minutes.
Every time I open a new terminal I need to run the `source` line again.

### 2. Quick check using the trained models already in `runs/` (about 2 minutes)

```bash
python sanity.py
python evaluate.py
```

- `sanity.py` downloads Fashion-MNIST into `data/` on the first run, takes about 15 seconds, and ends with `all hard checks passed` after 19 PASS lines.
- `evaluate.py` takes under a minute. It prints the results table and writes the tables and figures into `results/`.
  The first rows should look like `| rect | 10 | 10.13 | 10.57 | 15.16 | 19.68 |` and `| rect | 50 | 8.76 | 10.26 | 10.97 | 16.31 |`.
  The last column is the autoencoder and can differ from mine by about 0.1 dB if I retrain.

### 3. Open the interactive demo (a few seconds)

```bash
open demo/index.html               # on Linux: xdg-open demo/index.html, on Windows: start demo/index.html
```

It opens in the browser. I pick an image, drag over the second picture to hide pixels, and switch between the models, the bottleneck sizes and the image sets.
To rebuild it, I run `python make_demo.py` (it needs the models in `runs/` and `runs_ablation/`, and it downloads one small label file the first time).

### 4. Train the models again (optional, about 30 minutes)

```bash
python train.py --kind rect   --epochs 12 --out runs/rect
python train.py --kind random --epochs 12 --out runs/random
python train.py --kind blocks --epochs 12 --out runs/blocks
python evaluate.py
python sanity.py                   # now also checks the results themselves, expect [ok] lines
python make_demo.py                # so the demo uses the new models
```

Each run prints one line per epoch and takes about 10 minutes on my MacBook. After epoch 12 the validation hole-MSE should be about
0.030 (rect), 0.012 (random) and 0.020 (blocks), and each run ends with `saved to runs/<kind>/`.
Training is not exactly the same on every machine. I trained everything twice on my MacBook and once on a cloud machine, and the hole PSNR stayed within 0.1 dB.

### 5. Extra seeds (optional, about an hour)

```bash
bash run_seeds.sh                  # trains seeds 1 and 2 for each mask type, 6 runs
python seeds.py                    # compares all 3 seeds, writes results/seeds_summary.md
```

The last line should say `The order random > blocks > rect holds in 3 of 3 seeds.`

### If something goes wrong

- `No module named torch` (or `cv2`, `skimage`, `pandas`): the environment is not active. Run the `source .venv/bin/activate` line again.
- `pip install` fails on torch: install PyTorch for my system from pytorch.org first, then run `pip install -r requirements.txt` again.
- The download of Fashion-MNIST fails: check the internet connection and run the command again. The files go into `data/`.
- `python` is not found on a Mac: use `python3` instead.

## Code map

```
inpaint/masks.py       the three mask generators (True means missing), where I choose the fraction
inpaint/models.py      InpaintAE (corrupted image plus mask in, a 64-number bottleneck, the image out) and InpaintUNet (the same with skip connections)
inpaint/baselines.py   visible-pixel mean, mean training image, and Telea (classical inpainting from OpenCV)
inpaint/metrics.py     MSE, PSNR and SSIM, on the missing pixels and on the full image
inpaint/plots.py       the figures
train.py               trains one model per mask type
evaluate.py            scores the models and baselines on the same held-out masks
seeds.py               scores the matching model for several training seeds (the seeds come from run_seeds.sh)
evaluate_new_sets.py   scores the models on 8000 unseen Fashion-MNIST images, MNIST digits, natural photo patches and faces
ablations.py           scores the bottleneck-size and U-Net runs from run_ablations.sh
failure_cases.py       draws the worst reconstructions for each mask type
run_ablations.sh       trains the 36 bottleneck and U-Net models (add `quick` for a small version)
tests/                 pytest suite: masks, model (including no leaking of the hole), loss, metrics, baselines, headline numbers
make_demo.py           builds demo/index.html from the trained models in runs/ and runs_ablation/
demo/template.html     the page itself, before the weights are put in
run_seeds.sh           trains seeds 1 and 2 for each mask type
sanity.py              my bug checks (mask fractions, no leaking of the hole contents, overfitting one batch, ...)
```

## Decisions I made, and why

- **Metrics on the hole only.** I paste the visible pixels back into every output, so scores on the full image look better than they should, because nobody had to predict those pixels. My main metrics (`*_hole`) only score the missing pixels.
- **The model sees the mask.** The input is the corrupted image, with the hole zeroed out, plus the mask as a second channel. Without the mask, a hole on the black background would look the same as a real black pixel.
- **The loss** is the MSE on the hole pixels plus 0.1 times the MSE on the visible pixels.
- **New masks at every step.** I draw the missing fraction between 0.1 and 0.7, so the model trains on the whole range.
- **Splits.** Validation is the last 5000 training images. I only touch the test set in `evaluate.py`.

## What I did not do

1. Test the guess about context properly: random holes against rectangles at the same garment coverage.
2. Train longer, to see whether the 256-number bottleneck catches up.
3. Check what the 64 numbers encode (can the garment class be read from the bottleneck at 70% missing?).
4. Repeat the main experiment on CIFAR-10, and train on digits, photos or mixed data to see whether the failures on other kinds of image go away.
5. Use a perceptual metric (LPIPS) or an adversarial loss. MSE rewards blurry fills.
