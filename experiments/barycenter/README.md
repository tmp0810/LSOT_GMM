# Barycenter experiment

Run from the repository root after installing dependencies (`python -m pip install -e .`):

```bash
python -m experiments.barycenter.simple_initialization_grid \
    --config experiments/barycenter/configs/simple_initialization_grid.json
```

The single config contains all experiment settings, including the optimizer rates
and step budgets. By default the run compares MW2 with avg-LSOT-Mix, SMix, B and
B1D on four synthetic and four image-derived 2-D GMMs, at K = 10, 30, 50, 100.
Use `--methods MW2 min-LSOT-Mix min-LSOT-SMix min-LSOT-B min-LSOT-B1D` and a
different `--output-dir` for the minimum variants. The code's LSOT names are the
LSMT methods in the paper. The optional three-single-Gaussian control uses
`--cases gaussian`.

The bundled K=30 input GMMs are reused; other K values use synthetic Gaussian
refinement (spread 0.5), or full-covariance EM on the foreground coordinates of
the four 128x128 shapes, normalized by 127. All methods share the same inputs.
The 7x7 grid uses bilinear barycentric weights
[(1-x)(1-y), x(1-y), (1-x)y, xy]: four copied corners, twenty two-input edge
cells, and twenty-five four-input interior cells.

MW2 enumerates all Gaussian tuples, computes weighted Gaussian barycenters by
fixed-point iteration (100 iterations max, tolerance 1e-8), and solves the full
multi-marginal LP with HiGHS. Each min/avg-LSOT variant starts from the same
greedy mean matching tree with covariance spread 0.25, padded to
sum(K_j) - number_of_active_inputs + 1 components. It optimizes the weighted sum
of lifted Gaussian transport costs (minimum or average over the projection
bank for each input separately). Adam updates mixture logits and means; an
affine-invariant exponential update preserves positive definite covariances.

Both grid cases use 100 training directions, partial refresh of 25% every 10
steps, and an independent fixed 512-direction validation bank of the same
family/mode. The best checkpoint is selected every 10 steps, including the
initial GMM. Images run 100 steps and synthetic runs 200 steps. The hard
lifted transport loss, all default numerical settings and common MW2
evaluation are unchanged from the original grid experiment.

The default device is CPU (one thread). For GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.barycenter.simple_initialization_grid \
    --config experiments/barycenter/configs/simple_initialization_grid.json \
    --device cuda --output-dir results/barycenter_avg_lsmt_grid_cuda
```

GPU mode accelerates LSOT optimization and MW2 Gaussian tuple geometry
(batch size 32,768); data preparation, greedy initialization, the MW2 LP,
and evaluation remain on CPU. K=100 has 100 million tuple variables per
interior cell, so the MW2 LP still requires substantial host memory.

## Outputs

Under the configured output directory (default `results/barycenter_avg_lsmt_grid`):

- `experiment.json` and per-case/K `run_manifest.json`: resolved settings and
  input fingerprints. The same settings resume from completed cells; use a new
  output directory when changing settings.
- `metrics.csv`: node-level results. `final_mw2` is the common weighted squared
  MW2 objective. Other columns include independent min-LSOT-B test loss and
  distances to the MW2 reference.
- `summary.csv`: mean/std per fitted cell (`total_ms_mean`, `final_mw2_mean`,
  etc.), plus whole-grid timing statistics. Corners are excluded. `total_ms`
  is wall-clock solver time, including initialization, optimization and
  checkpoint selection, excluding mixture fitting, evaluation and plots.
  `transport_ms` is the transport phase only; `transport_time` is the median
  sum of transport times over the fitted cells, in milliseconds per grid.
- `<case>/K<K>/repeat_00/<method>/`: barycenter GMMs, initializations, validation
  histories, records, and full grid figures in PNG/PDF.
- Per-case/K comparisons, solver time figures, and scaling plots.

Quick smoke run:

```bash
python -m experiments.barycenter.simple_initialization_grid \
    --cases synthetic images --component-counts 4 --grid-size 3 --steps 1 \
    --methods MW2 min-LSOT-B avg-LSOT-B --output-dir results/barycenter_smoke
```

Run the focused numerical and integration tests with
`python -m pytest experiments/barycenter/test_grid.py`.
