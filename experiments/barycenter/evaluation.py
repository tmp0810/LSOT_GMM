"""Common quality metrics for the MW2 and lifted sliced barycenters."""
import numpy as np
import torch

from lsot.gaussians import gaussian_pair_costs
from lsot.projections import sample_projection_bank
from .fast_solver import FastObjective


def pair_cost_matrix(source, target):
    rows = torch.arange(source.count, device=source.weights.device).repeat_interleave(target.count)
    cols = torch.arange(target.count, device=source.weights.device).repeat(source.count)
    return gaussian_pair_costs(source, target, rows, cols).reshape(source.count, target.count)


def mw2_objective(inputs, weights, candidate):
    import ot
    value = 0.
    with torch.no_grad():
        for source, weight in zip(inputs, weights):
            if weight <= 0:
                continue
            costs = pair_cost_matrix(source, candidate).detach().cpu().numpy()
            a = source.weights.detach().cpu().numpy()
            b = candidate.weights.detach().cpu().numpy()
            value += float(weight)*float(ot.emd2(a, b, costs))
    return value


def mw2_distance_squared(source, target):
    return mw2_objective([source], [1.], target)


def sample_gmm(gmm, count, seed):
    rng = np.random.default_rng(seed)
    weights = gmm.weights.detach().cpu().numpy()
    means = gmm.means.detach().cpu().numpy()
    covs = gmm.covariances.detach().cpu().numpy()
    indices = np.searchsorted(weights.cumsum(), rng.random(count)).clip(max=gmm.count-1)
    normals = rng.standard_normal((count, gmm.dimension))
    return means[indices] + np.einsum("nij,nj->ni", np.linalg.cholesky(covs)[indices], normals)


def empirical_sw2(source, target, *, count, directions, seed):
    first, second = sample_gmm(source, count, seed), sample_gmm(target, count, seed)
    rng = np.random.default_rng(seed+1)
    bank = rng.normal(size=(source.dimension, directions))
    bank /= np.linalg.norm(bank, axis=0, keepdims=True)
    difference = np.sort(first @ bank, axis=0)-np.sort(second @ bank, axis=0)
    return float(np.sqrt(np.mean(difference**2)))


def evaluate(candidate, inputs, weights, args, seed, reference=None, *, bounds=(0., 1.)):
    from .plotting import density_grid
    row = dict(mw2_objective=mw2_objective(inputs, weights, candidate))
    for kind in args.test_kinds:
        bank = sample_projection_bank(2, args.test_L, kind=kind, seed=seed+2000003)
        with torch.no_grad():
            row[f'test_min_{kind}'] = float(FastObjective(inputs, weights, bank, kind, 'min')(candidate))
    row.update(relative_mw2_gap=None, mw2_to_reference=None,
               sw2_to_reference=None, density_l1_to_reference=None)
    if reference is not None:
        ref_cost = mw2_objective(inputs, weights, reference)
        _, a = density_grid(candidate, bounds, 128)
        _, b = density_grid(reference, bounds, 128)
        row.update(relative_mw2_gap=(row['mw2_objective']-ref_cost)/max(ref_cost, 1e-15),
                   mw2_to_reference=np.sqrt(max(0., mw2_distance_squared(reference, candidate))),
                   sw2_to_reference=empirical_sw2(reference, candidate, count=args.eval_samples,
                                                 directions=100, seed=seed+100000),
                   density_l1_to_reference=float(np.abs(a/a.sum()-b/b.sum()).sum()))
    return row
