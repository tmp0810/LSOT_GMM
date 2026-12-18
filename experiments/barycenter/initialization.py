"""Shared deterministic greedy initialization for min/avg-LSOT grids."""
from dataclasses import dataclass
import time

import numpy as np
import torch

from lsot.gaussians import GMM
from lsot.plans import SparsePlan
from .fast_solver import on_device, solve_mixed


GREEDY_CONFIG = dict(name='greedy_mean_spread0.25', kind='greedy',
                     geometry='mean', representative='moment', spread=.25)


@dataclass
class TupleCandidate:
    inputs: tuple
    indices: np.ndarray
    mass: np.ndarray
    gmm: GMM
    cost: float


def singleton(g):
    return TupleCandidate((g,), np.arange(g.count)[:, None], g.weights.numpy(), g, 0.)


def greedy_plan(a, b):
    """Exhaust residual masses along globally sorted pair costs (not an LP)."""
    costs = ((a.means[:, None] - b.means[None]) ** 2).sum(-1).numpy()
    aa, bb = a.weights.numpy().copy(), b.weights.numpy().copy()
    rows, cols, masses = [], [], []
    for index in np.argsort(costs.ravel(), kind='stable'):
        i, j = divmod(int(index), b.count)
        mass = min(aa[i], bb[j])
        if mass > 1e-14:
            rows.append(i); cols.append(j); masses.append(mass)
            aa[i] -= mass; bb[j] -= mass
    p = SparsePlan(torch.tensor(rows), torch.tensor(cols),
                   torch.tensor(masses, dtype=torch.float64), (a.count, b.count))
    if p.marginal_error(a, b) > 1e-9:
        raise ValueError('Greedy marginal error')
    return p


def arithmetic_join(a, b, plan, moment=False, spread=1., weights=None):
    """Direct moment averages, avoiding iterative Gaussian barycenters."""
    inputs = a.inputs + b.inputs
    indices = np.column_stack([a.indices[plan.rows.numpy()], b.indices[plan.cols.numpy()]])
    mass = plan.mass.numpy()
    means = np.stack([g.means.numpy()[indices[:, j]] for j, g in enumerate(inputs)], 1)
    covs = np.stack([g.covariances.numpy()[indices[:, j]] for j, g in enumerate(inputs)], 1)
    omega = np.ones(len(inputs)) if weights is None else np.asarray(weights, dtype=float)
    uniform = np.all(omega == omega[0])
    omega = omega/omega.sum()
    mean = means.mean(1) if uniform else np.einsum('j,tji->ti', omega, means)
    cov = covs.mean(1) if uniform else np.einsum('j,tjkl->tkl', omega, covs)
    if moment:
        delta = means - mean[:, None]
        if uniform:
            cov += spread * np.einsum('tji,tjk->tik', delta, delta) / len(inputs)
        else:
            cov += spread * np.einsum('j,tji,tjk->tik', omega, delta, delta)
    cross = np.sqrt(np.maximum(np.einsum('tjab,tba->tj', covs, cov) +
                     2*np.sqrt(np.maximum(np.linalg.det(covs)*np.linalg.det(cov)[:, None], 0)), 0))
    costs = ((means-mean[:, None])**2).sum(-1) + np.trace(covs, axis1=-2, axis2=-1) + \
            np.trace(cov, axis1=-2, axis2=-1)[:, None] - 2*cross
    result = GMM.from_numpy(mass, mean, cov)
    for j, g in enumerate(inputs):
        if np.max(np.abs(np.bincount(indices[:, j], mass, minlength=g.count)-g.weights.numpy())) > 1e-9:
            raise ValueError('Arithmetic tuple marginal error')
    return TupleCandidate(inputs, indices, mass, result,
                          float(mass @ (costs.mean(1) if uniform else costs @ omega)))


def initialize(inputs, weights=None):
    """Use the selected greedy-mean, quarter-spread initializer."""
    def merge(x, y, w):
        plan = greedy_plan(x.gmm, y.gmm)
        return arithmetic_join(x, y, plan, True, GREEDY_CONFIG['spread'], weights=w)

    if len(inputs) == 2:
        a, b = map(singleton, inputs)
        return merge(a, b, weights), 1
    omega = np.ones(len(inputs)) if weights is None else np.asarray(weights, dtype=float)
    if len(inputs) == 3 and all(g.count == 1 for g in inputs):
        a, b, c = map(singleton, inputs)
        return merge(merge(a, b, omega[:2]), c, omega), 1
    if len(inputs) != 4:
        raise ValueError('Greedy initialization needs two or four inputs, or three single Gaussians')
    candidates = []
    for order in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]:
        a, b, c, d = [singleton(inputs[i]) for i in order]
        w = omega[list(order)]
        candidates.append(merge(merge(a, b, w[:2]), merge(c, d, w[2:]), w))
    return min(candidates, key=lambda c: c.cost), len(candidates)


def pad(g, budget, seed):
    a, m, c = [v.numpy().copy() for v in (g.weights, g.means, g.covariances)]
    keep = a > 1e-12
    a, m, c = a[keep], m[keep], c[keep]
    a /= a.sum()
    if len(a) > budget:
        raise ValueError('Tree exceeds component budget; no silent reduction')
    rng = np.random.default_rng(seed)
    while len(a) < budget:
        i = int(a.argmax())
        shift = .01*np.linalg.cholesky(c[i]) @ rng.normal(size=2)
        a[i] *= .5
        a = np.r_[a, a[i]]
        m = np.vstack([m, m[i]+shift]); m[i] -= shift
        c = np.concatenate([c, c[i:i+1]])
    return GMM.from_numpy(a, m, c)


def fit_initialized(inputs, optimization, weights=None, *, kind='B', mode='min', device='cpu'):
    tick = time.perf_counter()
    candidate, count = initialize(inputs, weights)
    initial = pad(candidate.gmm, sum(g.count for g in inputs)-len(inputs)+1, 0)
    init_ms = (time.perf_counter()-tick)*1000
    if torch.device(device).type == 'cuda':
        gpu_inputs = [on_device(gmm, device) for gmm in inputs]
        result, history, stats = solve_mixed(gpu_inputs, on_device(initial, device),
                                             optimization, weights, kind=kind, mode=mode)
        result = on_device(result, 'cpu')
    else:
        result, history, stats = solve_mixed(inputs, initial, optimization, weights, kind=kind, mode=mode)
    return initial, result, history, dict(candidates=count, init_ms=init_ms,
                                         total_ms=(time.perf_counter()-tick)*1000, **stats)
