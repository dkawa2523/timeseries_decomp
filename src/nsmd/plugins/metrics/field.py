from __future__ import annotations

import numpy as np

from nsmd.core.types import DomainSpec


def field_metrics(true: np.ndarray, pred: np.ndarray, domain: DomainSpec) -> dict[str, float]:
    mask = domain.mask
    w = domain.weights[mask]
    y = np.asarray(true)[:, mask]
    p = np.asarray(pred)[:, mask]
    diff = y - p
    valid = np.isfinite(y) & np.isfinite(p)
    yv = y[valid]
    pv = p[valid]
    diffv = yv - pv
    sse = float(np.nansum(diffv**2))
    sst = float(np.nansum((yv - np.nanmean(yv)) ** 2)) if len(yv) else float("nan")
    out = {
        "rel_l2": float(np.sqrt(np.nansum(w[None, :] * diff**2)) / (np.sqrt(np.nansum(w[None, :] * y**2)) + 1e-12)),
        "mse": float(np.nanmean(diff**2)),
        "rmse": float(np.sqrt(np.nanmean(diff**2))),
        "mae": float(np.nanmean(np.abs(diff))),
        "max_abs": float(np.nanmax(np.abs(diff))),
        "r2": float(1.0 - sse / (sst + 1e-12)) if np.isfinite(sst) else float("nan"),
    }
    return out


def metrics_by_time(true: np.ndarray, pred: np.ndarray, domain: DomainSpec) -> np.ndarray:
    mask = domain.mask
    y = np.asarray(true)[:, mask]
    p = np.asarray(pred)[:, mask]
    diff = y - p
    num = np.sqrt(np.nansum(diff**2, axis=1))
    den = np.sqrt(np.nansum(y**2, axis=1)) + 1e-12
    return num / den


def boundary_band_mask(domain: DomainSpec, width: int = 2) -> np.ndarray:
    from scipy.ndimage import binary_dilation, binary_erosion
    m = domain.mask
    inner = binary_erosion(m, iterations=width, border_value=0)
    band = m & ~inner
    # If mask is too thin, fallback to valid mask.
    return band if band.any() else m


def domain_region_metrics(true: np.ndarray, pred: np.ndarray, domain: DomainSpec) -> dict[str, float]:
    band = boundary_band_mask(domain)
    interior = domain.mask & ~band
    out = {}
    for name, m in [("boundary", band), ("interior", interior if interior.any() else domain.mask)]:
        y = true[:, m]
        p = pred[:, m]
        diff = y - p
        out[f"{name}_rel_l2"] = float(np.sqrt(np.nansum(diff**2)) / (np.sqrt(np.nansum(y**2)) + 1e-12))
    return out
