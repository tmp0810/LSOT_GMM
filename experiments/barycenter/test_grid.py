"""Numerical and integration checks for the retained grid experiment."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from gmmot import create_cost_matrix_from_gmm, solveMMOT
from lsot.gaussians import GMM
from lsot.plans import average_lsot, minimum_lsot
from lsot.projections import PROJECTION_KINDS, sample_projection_bank, project_gaussians
from .data import (synthetic_example, image_cloud, bilinear_weights, grid_nodes, load_gmm,
                   prepare_data)
from .evaluation import evaluate
from .fast_geometry import project_components, TensorGMM
from .fast_solver import FastObjective
from .reference import mw2_barycenter
from .initialization import initialize, pad
from .simple_initialization_grid import parse_args, load_inputs


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_mw2_matches_original_notebook_functions():
    inputs = synthetic_example().inputs
    weights = np.array([.13, .22, .31, .34])
    original = [[g.count, g.weights.numpy(), g.means.numpy(), g.covariances.numpy()] for g in inputs]
    cost, means, covariances = create_cost_matrix_from_gmm(original, weights, N=10)
    plan = solveMMOT([g.weights.numpy() for g in inputs], cost)
    result = mw2_barycenter(inputs, weights, iterations=10)
    assert result.cost_squared == pytest.approx(float(np.sum(plan*cost)), abs=1e-12)
    selected = tuple(result.tuples.T)
    np.testing.assert_allclose(result.ground_costs, cost[selected], atol=1e-12)
    np.testing.assert_allclose(result.gmm.means.numpy(), means[selected], atol=1e-12)
    np.testing.assert_allclose(result.gmm.covariances.numpy(), covariances[selected], atol=1e-12)
    assert result.marginal_error < 1e-10


@pytest.mark.parametrize("weights", ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]))
def test_exact_corners(weights):
    inputs = synthetic_example().inputs
    result = mw2_barycenter(inputs, weights)
    assert result.gmm is inputs[np.argmax(weights)]
    assert result.cost_squared == 0


def test_weights_and_display_orientation():
    nodes = grid_nodes(7)
    assert len(nodes) == 49
    np.testing.assert_array_equal(bilinear_weights(0, 0), [1, 0, 0, 0])
    np.testing.assert_array_equal(bilinear_weights(1, 0), [0, 1, 0, 0])
    np.testing.assert_array_equal(bilinear_weights(0, 1), [0, 0, 1, 0])
    np.testing.assert_array_equal(bilinear_weights(1, 1), [0, 0, 0, 1])
    np.testing.assert_array_equal(nodes[6][-1], [0, 1, 0, 0])
    np.testing.assert_allclose(bilinear_weights(.5, .5), [.25]*4)


def test_notebook_image_preprocessing_uses_blue_nonzero_and_vertical_flip():
    image = np.full((2, 3, 3), 255, dtype=np.uint8)
    image[0, 1, 2] = 254  # Any nonzero 1-blue, not a threshold at 0.5.
    image[1, 2, 2] = 0
    image[0, 0, 0] = 0    # Red channel must not define the foreground.
    cloud, _ = image_cloud(image)
    np.testing.assert_array_equal(cloud, [[2, 0], [1, 1]])


def random_gmm(k, seed, d=2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, d, d))
    return GMM.from_numpy(rng.uniform(.2, 1, k), rng.normal(size=(k, d)),
                          .2*a @ a.transpose(0, 2, 1)+.1*np.eye(d))


def test_algebraic_b_projection_and_reference_covariance_iterations():
    g = random_gmm(5, 1)
    bank = sample_projection_bank(2, 11, kind="B", seed=4)
    torch.testing.assert_close(project_components(g, bank, "B"),
                               project_gaussians(g.means, g.covariances, bank, "B"),
                               atol=1e-11, rtol=1e-11)
    inputs = synthetic_example().inputs
    old, new = [mw2_barycenter(inputs, [.13, .27, .23, .37], fast=fast) for fast in [False, True]]
    assert old.cost_squared == pytest.approx(new.cost_squared, abs=1e-12)
    np.testing.assert_allclose(old.ground_costs, new.ground_costs, atol=1e-12)


def test_normalized_shared_em_cache(tmp_path):
    args = SimpleNamespace(image_dir=None, em_steps=3, em_tolerance=.001)
    paths, meta = prepare_data(tmp_path, 2, 0, args)
    times = [Path(p).stat().st_mtime_ns for p in paths]
    again, cached = prepare_data(tmp_path, 2, 0, args)
    assert paths == again and meta == cached
    assert times == [Path(p).stat().st_mtime_ns for p in paths]
    for path in paths:
        g = load_gmm(path)
        assert g.count == 2
        assert bool(((g.means >= 0) & (g.means <= 1)).all())
        assert torch.linalg.eigvalsh(g.covariances).min() >= 1e-6 - 1e-12
    assert all(row['settings']['coordinate_divisor'] == 127 for row in meta)


def test_missing_reference_does_not_invent_zero_gaps():
    data = synthetic_example()
    args = SimpleNamespace(test_kinds=['B1D'], test_L=4, eval_samples=16)
    result = evaluate(data.inputs[0], data.inputs, [.25]*4, args, 0)
    assert result['mw2_objective'] > 0
    assert result['relative_mw2_gap'] is None
    assert result['sw2_to_reference'] is None
    assert result['mw2_to_reference'] is None
    assert result['test_min_B1D'] >= result['mw2_objective'] - 1e-10


def test_reference_timings_do_not_change_result():
    data = synthetic_example(); times={}
    first = mw2_barycenter(data.inputs, [.25]*4, fast=True, iterations=3, timings=times)
    other = mw2_barycenter(data.inputs, [.25]*4, fast=True, iterations=3)
    assert first.cost_squared == pytest.approx(other.cost_squared, abs=1e-12)
    assert set(times) == {'tuple_setup_ms','gaussian_cost_ms','constraint_setup_ms','lp_ms'}
    assert min(times.values()) >= 0


def test_synthetic_scaling_distinct_components_mass_and_cache(tmp_path):
    args = SimpleNamespace(data='synthetic', synthetic_spread=.5)
    paths, records = prepare_data(tmp_path/'first', 10, 7, args)
    repeated, same = prepare_data(tmp_path/'second', 10, 7, args)
    bases = synthetic_example().inputs
    for i, (path, other) in enumerate(zip(paths, repeated)):
        a, b = load_gmm(path), load_gmm(other)
        torch.testing.assert_close(a.means, b.means, rtol=0, atol=0)
        assert a.count == 10 and len(torch.unique(a.means, dim=0)) == 10
        assert torch.linalg.eigvalsh(a.covariances).min() > 0
        offset = 0
        for parent, n in enumerate(records[i]['parent_counts']):
            assert float(a.weights[offset:offset+n].sum()) == pytest.approx(float(bases[i].weights[parent]))
            offset += n
        assert records[i]['fit_ms'] == 0 and records[i]['converged'] is None
    times = [Path(p).stat().st_mtime_ns for p in paths]
    prepare_data(tmp_path/'first', 10, 7, args)
    assert times == [Path(p).stat().st_mtime_ns for p in paths]
    changed, _ = prepare_data(tmp_path/'newseed', 10, 8, args)
    assert not torch.equal(load_gmm(paths[0]).means, load_gmm(changed[0]).means)
    with pytest.raises(ValueError):
        prepare_data(tmp_path/'small', 3, 0, args)


@pytest.mark.parametrize("kind", PROJECTION_KINDS)
@pytest.mark.parametrize("mode", ["min", "avg"])
@pytest.mark.parametrize("dense_threshold", [0, 4096])
def test_lifted_loss_and_gradients(kind, mode, dense_threshold):
    inputs = [random_gmm(3, 3), random_gmm(4, 5)]
    initial = random_gmm(5, 8)
    bank = sample_projection_bank(2, 17, kind=kind, seed=13)
    weights = [.37, .63]
    candidate = TensorGMM(initial.weights.clone().requires_grad_(),
                          initial.means.clone().requires_grad_(),
                          initial.covariances.clone().requires_grad_())
    actual = FastObjective(inputs, weights, bank, kind, mode,
                           dense_threshold=dense_threshold)(candidate)
    expected = sum(w*(average_lsot(g, candidate, bank, kind).cost(g, candidate)
                      if mode == "avg" else minimum_lsot(g, candidate, bank, kind).cost_squared)
                   for g, w in zip(inputs, weights))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual.backward()
    for param in (candidate.weights, candidate.means, candidate.covariances):
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_greedy_initializer_and_bundled_inputs(tmp_path):
    config = parse_args([])
    for case in ("synthetic", "images"):
        inputs, provenance = load_inputs(tmp_path/case, case, 30, config)
        assert provenance == "bundled mixed_fast K=30"
        assert len(inputs) == 4 and all(g.count == 30 for g in inputs)
        weights = [.13, .22, .31, .34]
        candidate, count = initialize(inputs, weights)
        assert count == 3
        for j, g in enumerate(candidate.inputs):
            np.testing.assert_allclose(np.bincount(candidate.indices[:, j], candidate.mass,
                                                   minlength=g.count), g.weights.numpy(), atol=1e-9)
        padded = pad(candidate.gmm, 117, 0)
        assert padded.count == 117


def test_grid_entry_point_and_resume(tmp_path):
    argv = ["--cases", "synthetic", "images", "--component-counts", "4",
            "--grid-size", "3", "--steps", "1", "--methods",
            "MW2", "min-LSOT-B", "avg-LSOT-B", "--output-dir", str(tmp_path),
            "--no-plots"]
    subprocess.run([sys.executable, '-m', 'experiments.barycenter.simple_initialization_grid', *argv], check=True)
    frame = pd.read_csv(tmp_path/"metrics.csv")
    assert len(frame) == 54
    active = frame[frame.active_inputs > 1]
    assert len(active) == 30
    assert np.isfinite(active.final_mw2).all()
    assert (active.total_ms >= active.transport_ms).all()
    mins = active[active.name == "min-LSOT-B"].sort_values(["case", "row", "col"])
    avgs = active[active.name == "avg-LSOT-B"].sort_values(["case", "row", "col"])
    np.testing.assert_allclose(mins.initial_mw2, avgs.initial_mw2, atol=1e-12)
    for column in ["grid_total_ms_mean", "grid_transport_ms_median", "final_mw2_mean"]:
        assert column in pd.read_csv(tmp_path/"summary.csv")
    records = sorted(tmp_path.rglob("records/*.json"))
    before = [path.read_bytes() for path in records]
    subprocess.run([sys.executable, '-m', 'experiments.barycenter.simple_initialization_grid', *argv], check=True)
    assert [path.read_bytes() for path in records] == before
