# Lifted Sliced Optimal Transport for Mixtures of Gaussians

Implementation of **Lifted Sliced Mixture Transport (LSMT)** by Minh-Phuc Truong and Khai Nguyen. LSMT constructs couplings by solving one-dimensional transport problems between projected Gaussian components, lifting the plans to the original mixtures, and evaluating them with the Gaussian Wasserstein ground cost.

Code labels map to the paper as follows: `Mix` = $G$, `SMix` = $G_{\mathrm{1D}}$, `B` = $B$, `B1D` = $\mathrm{B1D}$. In the paper, underlined LSMT denotes minimum aggregation (`min-LSOT-*`); non-underlined LSMT denotes average aggregation (`avg-LSOT-*`, or `LSOT-*` in color-transfer outputs). MW2 is the reference.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/tmp0810/LSOT_GMM.git
cd LSOT_GMM
python -m pip install -e .
```

Run the commands from the repository root. In Colab/Jupyter, prefix shell commands with `!` and use `%cd` to change directories.

## Experiments (Section 5)

The presets below reproduce the settings of the main-text experiments (minimum LSMT in Tables 1–4). The averaged variants in Appendix B use the same configs with the overrides shown below. `K` is the number of Gaussians in each input mixture and `L` the number of projections.

### 1. 1D and 2D interpolation

Use the two-component 1D and 2D GMM examples from the MW2 introduction notebook. Compute both LSMT aggregations with `L=100`, seed 0, and fixed endpoint couplings; use pairwise Gaussian displacement interpolation at t = 0, 0.2, ..., 1. Evaluate on 100 grid points in 1D and a 50-by-50 grid in 2D, with an entropically regularized grid-W2 baseline (regularization 0.001).

```bash
python -m experiments.intro.run --L 100 --output-dir results/intro
python -m experiments.intro.presentation --input-dir results/intro --L 100
```

**Outputs:** `results/intro/`, including the paper comparisons (`1d_interpolation_comparison` and `2d_interpolation_comparison`, PNG/PDF), method sequences, plans and `metrics.csv`. The presentation command only re-renders the saved W2, MW2 and min-LSMT-B1D sequences.

### 2. Color transfer

Six WikiArt painting pairs; full-covariance GMMs of normalized RGB pixels. Resize to maximum side 256, fit at most 10,000 pixels per image, and use **K = {5, 100, 500, 1000, 1500, 2000}**, L = 100. Apply the conditional-mean map and the same optional guided-filter postprocessing to every method. Table 1 and Figure 1 use the **raw** transferred images; the preset saves guided outputs separately. RGB W2 uses up to 256 shared evaluation pixels per image.

```bash
python -m experiments.color_transfer.wikiart_sweep \
    --config experiments/color_transfer/configs/wikiart_shared_kernel.json
```

**Outputs:** `results/color_transfer/wikiart_paper_min/`. Table 1: `method_k_summary.csv`, columns `transport_time` (mean per-pair median transport-plan time, ms) and `mean_color_w2`. Images are cached in `data/color_transfer/wikiart/`. [More details](docs/wikiart_k_sweep.md).

### 3. Barycenter

Four synthetic mixtures or four GMMs fitted to foreground image coordinates. Compute a 7-by-7 bilinear-weight grid for **K = {5, 10, 30, 40}**, copying the four input corners. Use the shared greedy mean-matching initializer with 2K − 1 components at edges and 4K − 3 in interiors. Optimize weights/means with Adam and covariances with affine-invariant Riemannian steps (200 synthetic steps; 100 image steps). Use L = 100, refresh 25% of directions every 10 steps, and select the best iterate on 512 fixed validation directions.

```bash
python -m experiments.barycenter.simple_initialization_grid \
    --config experiments/barycenter/configs/simple_initialization_grid.json
```

**Outputs:** `results/barycenter_paper_min_grid/`; `summary.csv` reports the mean squared MW2 barycenter objective (`final_mw2_mean`) and wall-clock solver time (`total_ms_mean` in ms, divide by 1,000 for the seconds per non-corner cell in Tables 2–3). Fitting and evaluation are excluded from solver time. The full-grid `transport_time` column is a different statistic, used in Appendix B.

### 4. Texture synthesis

Three StoRI references; resize to maximum side 256 and generate one ADSN sample per reference. Fit shared full-covariance GMMs to at most 10,000 overlapping 3-by-3 RGB patches (dimension 27) from each image. Use **K = {5, 50, 500, 1000, 1500, 2000}**, L = 100, apply the conditional-mean map, and reconstruct by averaging overlapping patches. Measure empirical W2 on up to 256 sampled patches per image with fixed evaluation locations.

```bash
python -m experiments.texture.run \
    --config experiments/texture/configs/paper.json
```

**Outputs:** `results/texture_paper_min/`. Table 4: `summary.csv`, columns `transport_time` (mean per-run median transport-plan time in ms) and `patch_w2_mean`. Synthesized images, `metrics.csv`, `timings.csv`, ADSN metrics and comparison figures are also saved. StoRI references are cached under `data/texture/stori/` from the pinned manifest.

## Appendix B: average LSMT (Tables 5–8)

Run the same numerical settings using average instead of minimum aggregation. Separate output directories keep the primary and appendix timings/results independent.

```bash
python -m experiments.color_transfer.wikiart_sweep \
    --config experiments/color_transfer/configs/wikiart_shared_kernel.json \
    --aggregations avg --output-dir results/color_transfer/wikiart_paper_avg

python -m experiments.barycenter.simple_initialization_grid \
    --config experiments/barycenter/configs/simple_initialization_grid.json \
    --methods MW2 avg-LSOT-Mix avg-LSOT-SMix avg-LSOT-B avg-LSOT-B1D \
    --output-dir results/barycenter_paper_avg_grid

python -m experiments.texture.run \
    --config experiments/texture/configs/paper.json \
    --methods MW2 avg-LSOT-Mix avg-LSOT-SMix avg-LSOT-B avg-LSOT-B1D \
    --output-dir results/texture_paper_avg
```

Tables 6–7 in the current manuscript use `transport_time` in `summary.csv` (total transport computation across all 45 fitted cells, in ms, median across grid repeats), not the per-cell total solver time from Tables 2–3. Use `final_mw2_mean` for the objective in either case.

## Execution notes

- The JSON presets retain the existing numerical optimizer, random seeds and evaluation settings. The guided-filtered metrics (e.g. `guided_color_w2`) are not the raw W2 reported in the main table.
- The color-transfer, barycenter and texture runs default to CPU; use `--device cuda` if available. The MW2 LP and GMM fitting where applicable run on CPU. The full multi-marginal MW2 problem at K=40 and higher-dimensional texture fits can be expensive.
- Override `--component-counts`, `--output-dir` or the relevant method selection to run smaller tests. Color transfer and barycenters resume compatible results. Use distinct output directories for different settings. `data/` and `results/` are ignored by Git.

Core modules are in `lsot/`, `param_proj/` and `distribution_proj/`; all four runners are under `experiments/`.
