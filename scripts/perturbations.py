"""Image perturbations for robustness testing.

Defined as module-level classes (not closures) so they can be pickled and sent
to DataLoader worker processes. Each is called as f(img, n), where n is the
sample index (used for a reproducible per-image random seed).
"""
import numpy as np
from scipy.ndimage import gaussian_filter


class GaussianNoise:
    def __init__(self, std, seed=9, lungs_only=True):
        self.std = std
        self.seed = seed
        self.lungs_only = lungs_only

    def __call__(self, img, n):
        rng = np.random.default_rng([self.seed, n])
        noise = rng.normal(0, self.std, img.shape)
        if self.lungs_only:
            noise = noise * (img > 0)
        return np.clip(img + noise, 0, 1)


class GaussianBlur:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img, n):
        s = (0,) * (img.ndim - 2) + (self.sigma, self.sigma)  # blur only spatial axes
        return gaussian_filter(img, sigma=s)
