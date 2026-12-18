# Lifted Sliced Optimal Transport for Gaussian Mixture Models

**LSOT-GMM** implements lifted sliced mixture transport (LSMT) for Gaussian mixture models (GMMs). We project the Gaussian components onto one-dimensional representations, solve the sliced transport problems, lift the couplings back to the components, and evaluate their costs using the Gaussian Wasserstein geometry. The implementation includes four projection families (`Mix`, `SMix`, `B`, `B1D`), average and minimum aggregation, and the mixture Wasserstein distance (MW2) as a reference.

## Installation

Python 3.10 or newer is required. Clone the repository and install the dependencies:

```bash
git clone https://github.com/tmp0810/LSOT_GMM.git
cd LSOT_GMM
python -m pip install -e .
```

Run all commands below from the repository root. In Google Colab or Jupyter, prefix shell commands with `!` (use `%cd LSOT_GMM` to change the notebook's working directory).

## Experiments

All commands use the current experiment presets. Here, `K` is the number of Gaussian components per input GMM and `L` is the number of sampled transport projections. The code uses `LSOT` in method/file names for the LSMT variants.

### 1. 1D and 2D interpolation

Compare interpolations between two GMMs in one and two dimensions. The paper-style figures compare the regularized grid W2 baseline, MW2, and min-LSMT-B1D at six time points from 0 to 1. The main run also computes the four average and four minimum variants.

```bash
python -m experiments.intro.run --L 100 --output-dir results/intro
python -m experiments.intro.presentation --input-dir results/intro --L 100
```

The first command computes and saves the couplings, interpolation sequences and metrics. The second regenerates the paper-style comparison from the saved sequences, without recomputing transport.

**Outputs:** `results/intro/`, including `1d_interpolation_comparison.png`, `2d_interpolation_comparison.png` (also PDF), `metrics.csv`, `plans/`, and `methods/`.

### 2. Color transfer

Evaluate color transfer on six WikiArt painting pairs. Fit full-covariance GMMs to normalized RGB pixels and map the source colors using the component coupling's conditional-mean map. The preset uses a maximum image side of 256 pixels, at most 10,000 fitting pixels per image, `L=100`, and `K` in {5, 10, 20, 50, 100, 200}. It compares MW2 with all four average and four minimum LSMT variants; guided filtering is disabled.

```bash
python -m experiments.color_transfer.wikiart_sweep \
    --config experiments/color_transfer/configs/wikiart_shared_kernel.json
```

Quality is measured by empirical RGB SW2 and W2 (2,048 and 256 sampled pixels, respectively, capped by the image size). The WikiArt images are downloaded and cached in `data/color_transfer/wikiart/` when needed.

**Outputs:** `results/color_transfer/wikiart_k_sweep/`, including transferred images, transport plans, `metrics.csv`, `pair_k_summary.csv`, `method_k_summary.csv`, and `plots/`. See [color-transfer details](docs/wikiart_k_sweep.md).

### 3. Barycenter

Compute GMM barycenters on a 7-by-7 grid of bilinear weights for four synthetic and four image-derived input GMMs, with `K` in {10, 30, 50, 100}. The preset compares the full multi-marginal MW2 reference with the four average LSMT variants using a shared greedy initialization and `L=100`. The four corner GMMs are copied directly; the remaining 45 grid nodes are fitted.

```bash
python -m experiments.barycenter.simple_initialization_grid \
    --config experiments/barycenter/configs/simple_initialization_grid.json
```

Input parameters and masks are bundled with the repository. The experiment evaluates the common squared MW2 barycenter objective and records solver times. In `summary.csv`, `total_ms_mean` is mean solver time per fitted cell, while `transport_time` is the median total transport time over a fitted grid.

**Outputs:** `results/barycenter_avg_lsmt_grid/`, including `metrics.csv`, `summary.csv`, fitted barycenters, initializations, optimization histories, and grid figures.

### 4. Texture synthesis

Evaluate one-scale texture synthesis on three StoRI exemplars (`ground1013_small.png`, `Fabric-02.png`, and `Rdesign5.png`). Start from an ADSN (asymptotic discrete spot noise) image, fit shared GMMs to overlapping 3-by-3 RGB patches (dimension 27), transport the patches with the conditional-mean map, and reconstruct the image by overlap averaging. The preset uses `K` in {10, 30, 50}, `L=100`, MW2 and the four average LSMT variants, at most 10,000 fitting patches per mixture, and a maximum image side of 256.

```bash
python -m experiments.texture.run \
    --config experiments/texture/configs/paper.json
```

The exemplar images are downloaded from a pinned StoRI image manifest and cached in `data/texture/stori/`. Evaluation includes patch SW2 (up to 2,048 patches), empirical patch W2 (up to 256 patches), RGB autocovariance RMSE, and runtime.

**Outputs:** `results/texture_min_lsmt/` (the existing preset directory name), including `metrics.csv`, `summary.csv`, `timings.csv`, `adsn_metrics.csv`, synthesized images, and comparison/sweep figures.

## Experiment settings

- Edit the JSON config files or use CLI overrides such as `--component-counts` and `--output-dir` for custom sweeps.
- For color transfer, select `--aggregations avg` or `--aggregations min`. For barycenter and texture synthesis, select the corresponding methods with `--methods`, e.g. `--methods MW2 min-LSOT-Mix min-LSOT-SMix min-LSOT-B min-LSOT-B1D`.
- The color-transfer, barycenter and texture presets run on CPU by default; pass `--device cuda` to use an available CUDA GPU. The MW2 linear programs and GMM fitting where applicable still run on CPU. The full MW2 barycenter LP at large K can require substantial host memory.
- Color transfer and barycenter resume completed results when the settings and inputs match. Use distinct output directories for different settings.
- Downloaded data and generated results are stored under `data/` and `results/`; both are ignored by Git.

## Repository layout

```text
lsot/                 Core Gaussian geometry, transport plans, and maps
param_proj/           Parameter-space projection families
distribution_proj/    Distribution-space projection families
experiments/intro/    1D and 2D interpolation
experiments/color_transfer/
experiments/barycenter/
experiments/texture/
```
