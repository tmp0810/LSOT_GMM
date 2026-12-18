"""Lifted sliced barycenter loss and mixed Adam/SPD optimization."""
from dataclasses import fields
import time

import numpy as np
import torch

from lsot.devices import synchronize
from lsot.gaussians import GMM
from lsot.plans import _monotone_entries, _projected_plan_entries
from lsot.projections import sample_projection_bank
from .fast_geometry import TensorGMM, pair_costs, project_components


def on_device(gmm, device):
    return GMM(*(tensor.detach().to(device=device, dtype=torch.float64).clone()
                 for tensor in (gmm.weights, gmm.means, gmm.covariances)))


def subset_bank(bank, indices):
    return type(bank)(*(getattr(bank, f.name)[indices] for f in fields(bank)))


def join_banks(first, second):
    return type(first)(*(torch.cat((getattr(first, f.name), getattr(second, f.name)))
                         for f in fields(first)))


def plan_entries(x, y, a, b):
    """Padded monotone plans; exact proportional-fiber fallback for ties."""
    xs, ix = x.T.sort(dim=1, stable=True)
    ys, iy = y.T.sort(dim=1, stable=True)
    ties = (xs[:, 1:] == xs[:, :-1]).any() | (ys[:, 1:] == ys[:, :-1]).any()
    if bool(ties):
        return _projected_plan_entries(x, y, a, b)
    i, j, mass = _monotone_entries(a[ix], b[iy])
    directions = torch.arange(x.shape[1], device=x.device)[:, None].expand_as(mass)
    return (directions.flatten(), torch.gather(ix, 1, i).flatten(),
            torch.gather(iy, 1, j).flatten(), mass.flatten())


def edge_costs(source, target, rows, cols):
    """Deduplicate repeated edges before Gaussian geometry/backpropagation."""
    keys, inverse = (rows*target.count+cols).unique(return_inverse=True)
    return pair_costs(source, target, keys//target.count, keys % target.count)[inverse]


class FastObjective:
    def __init__(self, inputs, weights, bank, kind, mode, *, dense_threshold=4096):
        if mode not in {"min", "avg"}:
            raise ValueError("Expected min or avg")
        if len(weights) != len(inputs) or np.any(np.asarray(weights) < 0) or not np.isclose(sum(weights), 1):
            raise ValueError("Invalid input weights")
        self.inputs = [(g, float(w)) for g, w in zip(inputs, weights) if w > 0]
        self.kind, self.mode = kind, mode
        self.dense_threshold = dense_threshold
        self.last_winners = []
        self.set_bank(bank)

    def set_bank(self, bank):
        self.bank = bank
        with torch.no_grad():
            self.projected_inputs = [project_components(g, bank, self.kind) for g, _ in self.inputs]

    def __call__(self, candidate):
        with torch.no_grad():
            y = project_components(candidate, self.bank, self.kind)
        total = candidate.weights.new_zeros(())
        self.last_winners = []
        for (source, weight), x in zip(self.inputs, self.projected_inputs):
            if source.count*candidate.count <= self.dense_threshold:
                # For tiny 2-D problems a dense algebraic cost is cheaper than
                # sorting twice + deduplicating sparse edges. Same hard loss.
                directions, rows, cols, masses = plan_entries(x, y, source.weights, candidate.weights)
                costs = pair_costs(source, candidate)
                scores = masses.new_zeros(self.bank.count).scatter_add(0, directions, masses*costs[rows, cols])
                value = scores.min() if self.mode == "min" else scores.mean()
                if self.mode == "min":
                    self.last_winners.append(scores.detach().argmin().reshape(1))
            elif self.mode == "min":
                with torch.no_grad():
                    directions, rows, cols, masses = plan_entries(x, y, source.weights, candidate.weights)
                    values = edge_costs(source, candidate, rows, cols)
                    scores = masses.new_zeros(self.bank.count).scatter_add_(0, directions, masses*values)
                    # Match torch.min's equal sharing of gradients at exact ties.
                    winners = torch.where(scores == scores.min())[0]
                    self.last_winners.append(winners[:1])
                _, rows, cols, masses = plan_entries(x[:, winners], y[:, winners],
                                                    source.weights, candidate.weights)
                value = (masses*edge_costs(source, candidate, rows, cols)).sum()/len(winners)
            else:
                _, rows, cols, masses = plan_entries(x, y, source.weights, candidate.weights)
                value = (masses*edge_costs(source, candidate, rows, cols)).sum()/self.bank.count
            total = total+weight*value
        return total


def covariance_step(covariance, gradient, rate):
    """Affine-invariant exponential step with a spectral step-size safeguard."""
    s = covariance.detach()
    g = (gradient + gradient.transpose(-1, -2)) / 2
    eig,vec=torch.linalg.eigh(s)
    root=(vec*eig.sqrt()[:,None,:]) @ vec.transpose(-1,-2)
    h=root @ g @ root
    size=torch.linalg.eigvalsh(h).abs().amax(-1).clamp_min(1e-30)
    eta=torch.minimum(torch.full_like(size,rate),4./size)
    result=root @ torch.matrix_exp(-eta[:,None,None]*h) @ root
    return (result + result.transpose(-1, -2)) / 2


def solve_mixed(inputs, initial, cfg, weights=None, *, kind='B', mode='min'):
    """Fit min/avg-LSOT; validate with the same mode on a fixed independent bank."""
    device = initial.weights.device
    synchronize(device)
    started = time.perf_counter()
    means = torch.nn.Parameter(initial.means.clone())
    logits = torch.nn.Parameter(initial.weights.log().clone())
    covariance = initial.covariances.clone()
    optimizer = torch.optim.Adam([
        dict(params=[logits], lr=cfg['mass']),
        dict(params=[means], lr=cfg['mean']),
    ])
    L = cfg['L']

    def make_bank(count, seed):
        return sample_projection_bank(initial.dimension, count, kind=kind, seed=seed,
                                      device=device, dtype=initial.weights.dtype)

    directions = make_bank(L, 0)
    validation_bank = make_bank(512, 1000003)
    omega = [1/len(inputs)] * len(inputs) if weights is None else weights
    # Cache projections of the fixed input GMMs once per bank. Count that
    # forward transport work, but keep bank sampling in the solver total only.
    synchronize(device)
    tick = time.perf_counter()
    train = FastObjective(inputs, omega, directions, kind, mode)
    validation = FastObjective(inputs, omega, validation_bank, kind, mode)
    synchronize(device)
    transport_s = time.perf_counter() - tick
    best, state, selected, history = float('inf'), None, 0, []

    def transport_objective(objective, gmm):
        nonlocal transport_s
        synchronize(device)
        tick = time.perf_counter()
        value = objective(gmm)
        synchronize(device)
        transport_s += time.perf_counter() - tick
        return value

    def candidate():
        return TensorGMM(logits.softmax(0), means, covariance)

    def checkpoint(step):
        nonlocal best, state, selected
        with torch.no_grad():
            g = candidate()
            value = float(transport_objective(validation, g))
            if not np.isfinite(value) or torch.linalg.eigvalsh(covariance).min() <= 0:
                raise FloatingPointError('Invalid covariance or loss')
            if value < best:
                best, selected = value, step
                state = tuple(t.detach().clone() for t in (g.weights, g.means, g.covariances))
            history.append(dict(step=step, validation=value, best_validation=best, selected_step=selected))

    checkpoint(0)
    for step in range(1, cfg['steps'] + 1):
        if cfg['sampling'] == 'partial' and step > 1 and (step - 1) % 10 == 0:
            # Average objectives have no winning slices. Keep the retained
            # portion in bank order; minimum objectives prioritize winners.
            winners = torch.cat(train.last_winners).unique().tolist() if train.last_winners else []
            keep = list(dict.fromkeys(winners + list(range(L))))[:L - L // 4]
            directions = join_banks(subset_bank(directions, torch.tensor(keep, device=device)),
                                   make_bank(L // 4, 10000019 + step))
            synchronize(device)
            tick = time.perf_counter()
            train.set_bank(directions)
            synchronize(device)
            transport_s += time.perf_counter() - tick
        optimizer.zero_grad(set_to_none=True)
        covariance = covariance.detach().requires_grad_(True)
        g = candidate()
        loss = transport_objective(train, g)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(covariance.grad).all():
            raise FloatingPointError(f'Nonfinite gradient/loss at step {step}')
        with torch.no_grad():
            mass = g.weights.detach().clamp_min(1e-10)
            new_cov = covariance_step(covariance, covariance.grad / mass[:, None, None], cfg['rate'])
        optimizer.step()
        covariance = new_cov
        if step % 10 == 0 or step == cfg['steps']:
            checkpoint(step)
    result = GMM(*state)
    synchronize(device)
    return result, history, dict(
        optimizer_ms=1000 * (time.perf_counter() - started), transport_ms=1000 * transport_s,
        selected_step=selected,
        validation_objective=best, status='max_steps', error='',
    )
