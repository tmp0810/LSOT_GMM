"""RGB preprocessing, shared GMM fitting and optional guided filtering."""
from pathlib import Path
import time
import warnings

import numpy as np
from PIL import Image, ImageOps
from sklearn.mixture import GaussianMixture


def read_rgb(path, max_side=None):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        if max_side is not None:
            if max_side < 1:
                raise ValueError("max_side must be positive or null")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float64) / 255.0


def save_rgb(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def fit_gmm(pixels, components, seed, *, fit_pixels=None, max_iter=100, tol=1e-3, reg_covar=1e-6):
    if components < 1 or components > len(pixels):
        raise ValueError("components must be between one and the number of pixels")
    training = pixels
    if fit_pixels is not None and fit_pixels < len(pixels):
        if fit_pixels < components:
            raise ValueError("fit_pixels must be at least the component count")
        ids = np.random.default_rng(seed).choice(len(pixels), fit_pixels, replace=False)
        training = pixels[ids]
    start = time.perf_counter()
    model = GaussianMixture(n_components=components, covariance_type="full", n_init=1,
                            init_params="kmeans", random_state=seed, max_iter=max_iter,
                            tol=tol, reg_covar=reg_covar).fit(training)
    elapsed = 1000 * (time.perf_counter() - start)
    if not model.converged_:
        warnings.warn("EM reached max_iter; convergence is recorded in metrics.csv", RuntimeWarning)
    return model, elapsed, len(training)


def guided_output(source, mapped, radius=10, epsilon=1e-4):
    from gmmot import guided_filter
    out = np.empty_like(source)
    for channel in range(3):
        out[..., channel] = source[..., channel] + guided_filter(
            mapped[..., channel] - source[..., channel], source[..., channel], radius, epsilon)
    return out
