# WikiArt color-transfer sweep

Run from the repository root after installing the dependencies:

```bash
python -m pip install -e .
python -m experiments.color_transfer.wikiart_sweep \
    --config experiments/color_transfer/configs/wikiart_shared_kernel.json
```

This is the only color-transfer experiment runner. Its single config defines
the selected WikiArt pairs (indices 2, 5, 8, 13, 14, 16), component counts
(5, 100, 500, 1000, 1500, 2000), MW2 and the four minimum LSOT variants
(Mix, SMix, B, B1D), and the full numerical setting. The code's LSOT method
names correspond to LSMT in the paper. Explicitly override the sweep settings
via the CLI. To reproduce Appendix B, run the average variants separately:

```bash
python -m experiments.color_transfer.wikiart_sweep \
    --config experiments/color_transfer/configs/wikiart_shared_kernel.json \
    --aggregations avg \
    --output-dir results/color_transfer/wikiart_paper_avg
```

## Experiment

- The pinned manifests in `wikiart/` define the original pair indices and
  image URLs. The six default pairs were chosen after examining earlier K=50
  results, so comparisons on them are exploratory rather than evidence of a
  universal LSOT advantage. Download missing paintings on demand; verified local PNG/JPG
  files in the configured image directory are reused. Use `--no-download`
  with a complete local cache. `--all-pairs` selects the whole manifest.
- Normalize RGB to [0, 1] and resize to a maximum side length of 256 while
  preserving aspect ratio. At each pair/K/data seed, fit full-covariance
  GMMs to at most 10,000 pixels of each image. Every method shares both fits.
- Use L=100 projections with a fixed bank per family (Mix/SMix share a bank),
  and compute the lifted plan using the average or minimum rule. MW2 solves
  the exact discrete component OT problem with the same batched Gaussian
  cost kernel and POT. Its original implementation is checked outside the
  transport timer when `verify_mw2` is true.
- Apply the posterior-weighted conditional-mean map to the source pixels.
  Evaluate root SW2 (up to 2,048 sampled pixels, 128 directions) and empirical
  W2 (up to 256 sampled pixels) on clipped float RGB before PNG quantization.
  The evaluation bank is shared across methods. The preset also applies the same guided filter (radius 10, epsilon 1e-4)
  to all methods. Figure 1 and the paper's W2 tables use the **raw** images
  and `color_w2`; guided outputs and metrics are stored separately.
- By default use float64 on CPU, one thread, one warm-up and three timed
  trials. `--device cuda` uses the existing CUDA path. GMM fitting and the MW2
  LP remain on CPU.

## Outputs

The default output directory is `results/color_transfer/wikiart_paper_min`.

| File | Content |
| --- | --- |
| `sweep_config.json` | Resolved experiment and completed K values |
| `metrics.csv` | All pair/K/seed/method runs |
| `pair_k_summary.csv` | Per-pair means and descriptive run SD |
| `method_k_summary.csv` | Equal-pair-weight method summaries |
| `K_<K>/<pair>/seed_<seed>/` | Transferred images, GMMs, projection/evaluation banks, plans and timings |
| `plots/` | Per-pair and per-method curves, combined figure and trend tables |

`transport_time` in the method summary is the mean across pairs of median
transport time (ms) over timed trials (also averaged over data/projection
seed runs when applicable). The timer includes plan construction and
Gaussian cost evaluation; it excludes GMM fitting, bank sampling, mapping,
I/O, and pixel evaluation.

Increasing K need not monotonically improve pixel SW2 or W2: fitted GMMs,
plans and conditional-mean maps all change. Pixel distances measure color
matching, not visual structure or subjective quality. For multiple runs,
plot shading represents descriptive standard deviation, not a confidence
interval. Unmeasured K values break curves rather than inventing data.

The same settings and image hashes resume completed pair/K runs. Use
`--no-resume` to recompute or a new output directory for different settings.
The plot utility can also regenerate plots from saved results without
refitting any mixtures:

```bash
python -m experiments.color_transfer.plot_wikiart_sweep \
    --input results/color_transfer/wikiart_paper_min/pair_k_summary.csv \
    --metric color_w2
```

## Checks

Run the offline regression tests:

```bash
python -m pytest experiments/color_transfer/test_wikiart_sweep.py
```

Earlier single-image and alternative optimization sweep runners have been removed from the active experiment. Their historical source and results remain in Git history; other legacy notes in `docs/` refer to those archived runners.
