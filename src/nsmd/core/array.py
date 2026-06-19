from __future__ import annotations

import numpy as np
from .types import DomainSpec


def flatten_field(field: np.ndarray, domain: DomainSpec) -> np.ndarray:
    """Return [n_valid, T] matrix from [T, ny, nx] field."""
    arr = np.asarray(field)
    if arr.ndim != 3:
        raise ValueError(f"field must have shape [T, ny, nx], got {arr.shape}")
    return arr[:, domain.mask].T


def unflatten_matrix(matrix: np.ndarray, domain: DomainSpec) -> np.ndarray:
    """Return [T, ny, nx] field from [n_valid, T] matrix."""
    mat = np.asarray(matrix)
    if mat.ndim != 2:
        raise ValueError(f"matrix must have shape [n_valid, T], got {mat.shape}")
    out = np.full((mat.shape[1], *domain.shape), np.nan, dtype=float)
    out[:, domain.mask] = mat.T.real
    return out


def masked_weights_vector(domain: DomainSpec) -> np.ndarray:
    w = np.asarray(domain.weights, dtype=float)[domain.mask]
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    return w


def rel_l2(true: np.ndarray, pred: np.ndarray, domain: DomainSpec, eps: float = 1e-12) -> float:
    mask = domain.mask
    w = domain.weights[mask]
    diff = np.asarray(true)[:, mask] - np.asarray(pred)[:, mask]
    ref = np.asarray(true)[:, mask]
    num = np.sqrt(np.nansum(w[None, :] * diff**2))
    den = np.sqrt(np.nansum(w[None, :] * ref**2)) + eps
    return float(num / den)
