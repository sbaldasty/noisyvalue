"""Linear algebra for covariances that may leave some directions fixed."""

from __future__ import annotations

import numpy as np


def directions(covariance: np.ndarray, scale: float) -> np.ndarray:
    """A matrix that turns standard Gaussians into ones with this covariance,
    without the directions that hardly vary compared to the variance `scale`."""
    values, vectors = np.linalg.eigh(covariance)
    free = values > 1e-12 * scale
    return vectors[:, free] * np.sqrt(values[free])


def inverse(covariance: np.ndarray) -> np.ndarray:
    """The inverse of a covariance, or where some directions do not vary, the
    pseudoinverse, which leaves those out."""
    result = np.zeros_like(covariance)
    free = np.flatnonzero(np.diag(covariance) > 0)
    spread = np.sqrt(np.diag(covariance)[free])
    scaled = covariance[np.ix_(free, free)] / spread / spread[:, None]
    try:
        singular = np.diag(np.linalg.cholesky(scaled)).min(initial=1) < 1e-4
    except np.linalg.LinAlgError:
        singular = True
    if singular:
        values, vectors = np.linalg.eigh(scaled)
        varies = values > 1e-10 * max(1, len(values))
        inverse = vectors[:, varies] / values[varies] @ vectors[:, varies].T
    else:
        inverse = np.linalg.inv(scaled)
    result[np.ix_(free, free)] = (inverse + inverse.T) / 2 / spread / spread[:, None]
    return result
