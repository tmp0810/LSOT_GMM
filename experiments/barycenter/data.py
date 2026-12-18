"""Exact synthetic parameters and notebook-equivalent image preprocessing."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import time
import warnings
from pathlib import Path
import zlib

import numpy as np
from PIL import Image
from lsot.gaussians import GMM
from .utils import write_json

ASSET_FILE = Path(__file__).with_name("assets") / "notebook_masks.json"
SHAPE_NAMES = ("redcross", "duck", "star", "batman")
NOTEBOOK_COMMIT = "0984edc826b113e35c3260b699a4ff49ab39d25f"
NOTEBOOK_URL = ("https://github.com/judelo/gmmot/blob/" + NOTEBOOK_COMMIT
                + "/python/GMM_OT_Barycenters.ipynb")


@dataclass
class Case:
    name: str
    inputs: list[GMM]
    bounds: tuple[float, float]
    density_grid: int
    metadata: dict


def gaussian_example():
    means = np.array([[-1., -1.], [-1., 1.], [np.sqrt(3) - 1, 0.]])
    covariances = .05 * np.array([
        [[1., .7], [.7, 1.]], [[1., .1], [.1, 1.]], [[1., 0.], [0., 1.]]])
    inputs = [GMM.from_numpy([1.], means[j:j+1], covariances[j:j+1])
              for j in range(3)]
    return Case("gaussian", inputs, (-2., 2.), 50,
                {"source": NOTEBOOK_URL, "source_cell": 3})


def synthetic_example():
    """Preserve the notebook's gmm order: 0, 1, 2, 3 (not definition order)."""
    inputs = [
        GMM.from_numpy([1/3]*3, [[.5, .75], [.5, .25], [.5, .5]],
                       .25*np.array([[[.1, 0], [0, .005]],
                                      [[.1, 0], [0, .005]],
                                      [[.060, .05], [.05, .05]]])),
        GMM.from_numpy([.25]*4, [[.25, .25], [.75, .75],
                                [.25, .75], [.75, .25]],
                       np.repeat((.01*np.eye(2))[None], 4, axis=0)),
        GMM.from_numpy([.25]*4, [[.5, .75], [.5, .25], [.25, .5], [.75, .5]],
                       .25*np.array([[[.1, 0], [0, .005]],
                                      [[.1, 0], [0, .005]],
                                      [[.005, 0], [0, .1]],
                                      [[.005, 0], [0, .1]]])),
        GMM.from_numpy([1/3]*3, [[.8, .7], [.2, .7], [.5, .3]],
                       [[[.02, .01], [.01, .01]],
                        [[.02, -.01], [-.01, .01]],
                        [[.06, 0], [0, .01]]]),
    ]
    return Case("synthetic", inputs, (0., 1.), 50,
                {"source": NOTEBOOK_URL, "source_cells": [8, 10, 12]})


def bilinear_weights(tx, ty):
    if not (0 <= tx <= 1 and 0 <= ty <= 1):
        raise ValueError("tx and ty must lie in [0,1]")
    return np.array([(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty])


def grid_nodes(size):
    if size < 2:
        raise ValueError("grid size must be at least two")
    # Notebook display uses gmminterp[i + nb_images*j]: columns are tx.
    return [(row, col, col/(size-1), row/(size-1),
             bilinear_weights(col/(size-1), row/(size-1)))
            for row in range(size) for col in range(size)]


def bundled_masks():
    manifest = json.loads(ASSET_FILE.read_text())
    masks = {}
    for name in SHAPE_NAMES:
        entry = manifest["masks"][name]
        packed = np.frombuffer(zlib.decompress(base64.b64decode(entry["data"])),
                               dtype=np.uint8)
        mask = np.unpackbits(packed, bitorder="big").reshape(manifest["shape"]).astype(bool)
        digest = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
        if digest != entry["mask_sha256"]:
            raise ValueError(f"Corrupt bundled mask: {name}")
        masks[name] = mask
    return masks, manifest


def image_cloud(image):
    """Notebook: u=1-blue; nonzero(u[::-1,:]); X=(column, flipped row).

    Every nonzero pixel has equal mass. No thresholding, resizing, spatial
    normalization, intensity weighting, or random pixel subsampling is used.
    """
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError("The notebook expects an RGB/RGBA PNG")
    blue = pixels[..., 2].astype(np.float64)
    if np.issubdtype(pixels.dtype, np.integer):
        blue /= np.iinfo(pixels.dtype).max
    mask = (1-blue) != 0
    rows, cols = np.nonzero(mask[::-1, :])
    if not len(rows):
        raise ValueError("Image has no nonzero foreground pixels")
    return np.column_stack((cols, rows)).astype(np.float64), mask


def save_gmm(path, gmm, **extra):
    path = Path(path)
    temporary = path.with_name(path.stem+".tmp.npz")
    np.savez_compressed(temporary, weights=gmm.weights.detach().cpu().numpy(),
                        means=gmm.means.detach().cpu().numpy(),
                        covariances=gmm.covariances.detach().cpu().numpy(), **extra)
    temporary.replace(path)


def load_gmm(path, *, device="cpu"):
    with np.load(path) as data:
        return GMM.from_numpy(data["weights"], data["means"], data["covariances"],
                              device=device)


def prepare_synthetic_data(folder, k, seed, args):
    """Refine the four original synthetic shapes into K distinct components.

    For parent N(m,S), child means are N(m,tau*S), child covariance
    (1-tau)*S. Parent mass is divided equally among its children. The expected
    child mixture equals the parent distribution; finite realizations differ.
    No EM and no replicated identical atoms. Prefix RNG per parent pairs K runs.
    """
    folder.mkdir(parents=True, exist_ok=True)
    tau = args.synthetic_spread
    bases = synthetic_example().inputs
    if k < max(g.count for g in bases) or not 0 < tau < 1:
        raise ValueError('Synthetic scaling requires K>=4 and 0<synthetic_spread<1')
    paths, records = [], []
    for index, base in enumerate(bases):
        arrays = [t.numpy() for t in (base.weights, base.means, base.covariances)]
        w, m, c = arrays
        settings = dict(generator='synthetic_gaussian_refinement_v1', K=k, seed=seed,
                        input_index=index, spread=tau,
                        template_sha256=hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest())
        path, meta = folder/f'input_{index}.npz', folder/f'input_{index}.json'
        cached = json.loads(meta.read_text()) if meta.exists() else None
        if path.exists() and cached and cached['settings'] == settings:
            info = cached
        else:
            tick = time.perf_counter()
            expected = (k-base.count)*w
            counts = 1+np.floor(expected).astype(int)
            order = np.argsort(-(expected-np.floor(expected)), kind='stable')
            counts[order[:k-int(counts.sum())]] += 1
            means, covariances, masses = [], [], []
            for parent, count in enumerate(counts):
                rng = np.random.default_rng(np.random.SeedSequence([seed, index, parent]))
                means.append(m[parent]+np.sqrt(tau)*rng.standard_normal((count, 2)) @ np.linalg.cholesky(c[parent]).T)
                covariances.append(np.repeat(((1-tau)*c[parent])[None], count, axis=0))
                masses.append(np.full(count, w[parent]/count))
            g = GMM.from_numpy(np.concatenate(masses), np.concatenate(means), np.concatenate(covariances))
            elapsed = 1000*(time.perf_counter()-tick)
            save_gmm(path, g)
            info = dict(settings=settings, name=f'synthetic_{index}', origin='original_synthetic_parameter_refinement',
                        parent_counts=counts.tolist(), fit_ms=0., generation_ms=elapsed,
                        converged=None, iterations=0, warnings=[])
            write_json(meta, info)
        paths.append(str(path.resolve())); records.append(info)
    write_json(folder/'manifest.json', dict(provenance='synthetic_example Gaussian refinements; not image data',
        domain='same ambient coordinates as original synthetic; Gaussian tails are not clipped', fits=records))
    return paths, records


def prepare_data(folder, k, seed, args):
    """Fit all foreground points in [0,1]^2; shared cached inputs for all solvers."""
    if getattr(args, 'data', 'images') == 'synthetic':
        return prepare_synthetic_data(folder, k, seed, args)
    from PIL import Image
    from sklearn.mixture import GaussianMixture
    folder.mkdir(parents=True, exist_ok=True)
    masks, provenance = bundled_masks()
    paths, fits = [], []
    for index, name in enumerate(SHAPE_NAMES):
        if args.image_dir:
            pixels = np.asarray(Image.open(Path(args.image_dir)/f'{name}.png'))
            origin = 'user_original_png'
        else:
            pixels = np.repeat(np.where(masks[name], 0, 255)[..., None], 3, axis=2).astype(np.uint8)
            origin = 'bundled_notebook_output_recovered_mask'
        cloud, mask = image_cloud(pixels)
        if mask.shape != (128, 128):
            raise ValueError(f'{name}: expected 128x128 image')
        cloud = cloud/127.  # SAME coordinate scale for all shapes, K and methods.
        settings = dict(K=k, seed=seed, cloud_sha256=hashlib.sha256(cloud.tobytes()).hexdigest(),
                        coordinate_divisor=127, max_iter=args.em_steps,
                        tol=args.em_tolerance, reg_covar=1e-6, n_init=1, covariance_type='full')
        path, meta_path = folder/f'input_{index}.npz', folder/f'input_{index}.json'
        cached = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if path.exists() and cached and cached['settings'] == settings:
            info = cached
        else:
            tick = time.perf_counter()
            fit = GaussianMixture(n_components=k, random_state=seed, n_init=1,
                                  max_iter=args.em_steps, tol=args.em_tolerance,
                                  reg_covar=1e-6, covariance_type='full')
            with warnings.catch_warnings(record=True) as messages:
                fit.fit(cloud)
            info = dict(settings=settings, name=name, origin=origin,
                        points=len(cloud), fit_ms=1000*(time.perf_counter()-tick),
                        converged=bool(fit.converged_), iterations=int(fit.n_iter_),
                        warnings=[str(w.message) for w in messages])
            save_gmm(path, GMM.from_numpy(fit.weights_, fit.means_, fit.covariances_))
            write_json(meta_path, info)
        Image.fromarray(pixels).save(folder/f'{name}.png')
        paths.append(str(path.resolve()))
        fits.append(info)
    write_json(folder/'manifest.json', dict(provenance=provenance['provenance'], fits=fits))
    return paths, fits
