"""MW2 multi-marginal LP, retaining the notebook's N=10 Gaussian iteration.

Vectorized SPD square roots and sparse LP constraints implement the same
finite problem as create_cost_matrix_from_gmm / solveMMOT in gmmot.py.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import warnings
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from lsot.devices import synchronize
from lsot.gaussians import GMM
from .tuple_costs import BatchedGaussianTuples, tuple_constraints


def arrays(gmm):
    return tuple(t.detach().cpu().numpy() for t in
                 (gmm.weights, gmm.means, gmm.covariances))


def spd_sqrt(matrix, *, fast=False):
    if fast and matrix.shape[-1] == 2:
        matrix = .5*(matrix + np.swapaxes(matrix, -1, -2))
        determinant = np.maximum(np.linalg.det(matrix), 0)
        root_det = np.sqrt(determinant)
        denom = np.sqrt(np.maximum(np.trace(matrix, axis1=-2, axis2=-1)+2*root_det, 0))
        return (matrix+root_det[..., None, None]*np.eye(2))/np.maximum(
            denom[..., None, None], np.finfo(float).tiny)
    values, vectors = np.linalg.eigh(.5*(matrix + np.swapaxes(matrix, -1, -2)))
    if np.any(values < -1e-10):
        raise ValueError("Matrix square root requires a positive semidefinite input")
    return (vectors*np.sqrt(np.maximum(values, 0))[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def gaussian_barycenters(means, covariances, weights, *, iterations=10, roots=None,
                         fast=False, tolerance=0., return_info=False):
    """Batched notebook GaussianBarycenterW2; axes are (tuple,input,d,...)."""
    means, covariances = np.asarray(means), np.asarray(covariances)
    weights = np.asarray(weights, dtype=float)
    if iterations < 1 or means.ndim != 3 or len(weights) != means.shape[1]:
        raise ValueError("Invalid Gaussian barycenter shapes or iteration count")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Barycenter weights must be nonnegative and sum to one")
    count, _, dimension = means.shape
    mean = np.einsum("j,tjd->td", weights, means)
    covariance = np.broadcast_to(np.eye(dimension), (count, dimension, dimension)).copy()
    relative_change = float("inf")
    for iteration in range(iterations):
        previous = covariance
        root = spd_sqrt(covariance, fast=fast)
        middle = root[:, None] @ covariances @ root[:, None]
        covariance = np.einsum("j,tjab->tab", weights, spd_sqrt(middle, fast=fast))
        if tolerance or return_info:
            relative_change = float(np.max(np.linalg.norm(covariance-previous, axis=(-2, -1)) /
                                    np.maximum(np.linalg.norm(previous, axis=(-2, -1)), 1e-15)))
            if tolerance and relative_change <= tolerance:
                break
    covariance = .5*(covariance + np.swapaxes(covariance, -1, -2))
    if fast and dimension == 2:
        cross = np.sqrt(np.maximum(
            np.einsum("tjab,tba->tj", covariances, covariance)
            + 2*np.sqrt(np.maximum(np.linalg.det(covariances)*np.linalg.det(covariance)[:, None], 0)), 0))
    else:
        roots = spd_sqrt(covariances) if roots is None else roots
        middle = roots @ covariance[:, None] @ roots
        cross = np.sqrt(np.maximum(np.linalg.eigvalsh(.5*(middle+np.swapaxes(middle,-1,-2))), 0)).sum(-1)
    trace = np.trace(covariances, axis1=-2, axis2=-1) + np.trace(covariance, axis1=-2, axis2=-1)[:, None]
    costs = ((means-mean[:, None])**2).sum(-1) + trace - 2*cross
    result = (mean, covariance, np.maximum(costs, 0) @ weights)
    if return_info:
        return (*result, {"covariance_iterations": iteration+1,
                          "covariance_relative_change": relative_change,
                          "covariance_tolerance_met": bool(relative_change <= tolerance) if tolerance else None})
    return result


@dataclass
class ReferenceResult:
    gmm: GMM
    tuples: np.ndarray
    masses: np.ndarray
    ground_costs: np.ndarray
    cost_squared: float
    marginal_error: float
    covariance_iterations: int = 0
    covariance_relative_change: float = 0.
    covariance_tolerance_met: bool | None = None


def mw2_barycenter(inputs, weights, *, iterations=10, fast=False, tolerance=0.,
                   timings=None, lp_threads=None, gaussian_device=None, tuple_batch_size=32768):
    """Solve the same CPU LP; optionally calculate 2-D Gaussian tuples on CUDA."""
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(inputs) or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Invalid input weights")
    active = np.flatnonzero(weights > 0)
    if len(active) == 1:
        source = inputs[active[0]]
        w, _, _ = arrays(source)
        return ReferenceResult(source, np.arange(source.count)[:, None], w, np.zeros(source.count), 0., 0.)
    if iterations < 1:
        raise ValueError('iterations must be positive')
    phase_started = time.perf_counter()
    selected = [inputs[j] for j in active]
    probabilities, means, covariances = zip(*(arrays(gmm) for gmm in selected))
    shape = tuple(len(p) for p in probabilities)
    batched = None
    if gaussian_device is None:
        tuples = np.indices(shape).reshape(len(shape), -1).T
        tuple_means = np.stack([means[j][tuples[:, j]] for j in range(len(shape))], axis=1)
        tuple_covariances = np.stack([covariances[j][tuples[:, j]] for j in range(len(shape))], axis=1)
    else:
        batched = BatchedGaussianTuples(means, covariances, weights[active], gaussian_device, tuple_batch_size)
        synchronize(batched.device)
    if timings is not None:
        timings["tuple_setup_ms"] = 1000*(time.perf_counter()-phase_started)
    phase_started = time.perf_counter()
    if batched is None:
        centers, covs, costs, info = gaussian_barycenters(tuple_means, tuple_covariances,
                                                   weights[active], iterations=iterations,
                                                   fast=fast, tolerance=tolerance, return_info=True)
    else:
        costs, batch_steps, info = batched.costs(iterations, tolerance)
    if timings is not None:
        timings["gaussian_cost_ms"] = 1000*(time.perf_counter()-phase_started)
    phase_started = time.perf_counter()
    if batched is None:
        count = len(tuples)
        offsets = np.cumsum((0,) + shape[:-1])
        rows = np.concatenate([tuples[:, j]+offsets[j] for j in range(len(shape))])
        cols = np.tile(np.arange(count), len(shape))
        constraints = coo_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(sum(shape), count)).tocsr()
    else:
        constraints = tuple_constraints(shape, tuple_batch_size)
    rhs = np.concatenate(probabilities)
    if timings is not None:
        timings["constraint_setup_ms"] = 1000*(time.perf_counter()-phase_started)
    phase_started = time.perf_counter()
    options = {} if lp_threads is None else {"threads": lp_threads}
    with warnings.catch_warnings():
        if lp_threads is not None:
            # SciPy forwards this native HiGHS option but may warn about it.
            warnings.filterwarnings("ignore", r"Unrecognized options detected:.*threads.*",
                                    OptimizeWarning)
        result = linprog(costs, A_eq=constraints, b_eq=rhs, bounds=(0, None),
                         method="highs", options=options)
    if timings is not None:
        timings["lp_ms"] = 1000*(time.perf_counter()-phase_started)
    if not result.success:
        raise RuntimeError(f"MW2 multi-marginal LP failed: {result.message}")
    masses = np.maximum(result.x, 0)
    error = float(np.max(np.abs(constraints @ masses-rhs)))
    if error > 1e-7:
        raise RuntimeError(f"MW2 multi-marginal marginal error: {error}")
    keep = masses > 0
    if batched is None:
        active_tuples, active_means, active_covs = tuples[keep], centers[keep], covs[keep]
    else:
        indices = np.flatnonzero(keep)
        active_tuples = np.column_stack(np.unravel_index(indices, shape))
        phase_started = time.perf_counter()
        active_means, active_covs = batched.active_centers(indices, batch_steps)
        if timings is not None:
            timings['gaussian_cost_ms'] += 1000*(time.perf_counter()-phase_started)
    gmm = GMM.from_numpy(masses[keep], active_means, active_covs)
    return ReferenceResult(gmm, active_tuples, masses[keep], costs[keep],
                           float(masses @ costs), error, **info)


def fit_mw2(inputs, config, weights, *, gaussian_device=None, tuple_batch_size=32768):
    timings = {}
    start = time.perf_counter()
    solved = mw2_barycenter(inputs, weights, iterations=config['gaussian_iterations'],
                            tolerance=config['gaussian_tolerance'], fast=True,
                            timings=timings, lp_threads=1, gaussian_device=gaussian_device,
                            tuple_batch_size=tuple_batch_size)
    timings['total_ms'] = 1000 * (time.perf_counter() - start)
    return solved, timings
