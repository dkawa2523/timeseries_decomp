from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from nsmd.core.array import flatten_field, unflatten_matrix
from nsmd.core.registry import register_decomposer
from nsmd.core.types import DecompResult, DomainSpec, SequenceDataset, SequenceSample
from .base import check_domain


def zigzag_indices(ny: int, nx: int, max_modes: int) -> list[tuple[int, int]]:
    inds = [(iy, ix) for iy in range(ny) for ix in range(nx)]
    inds.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2, p[0], p[1]))
    return inds[:max_modes]


def fft_indices(ny: int, nx: int, max_modes: int) -> list[tuple[int, int]]:
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    inds = [(iy, ix) for iy in range(ny) for ix in range(nx)]
    inds.sort(key=lambda p: (ky[p[0]] ** 2 + kx[p[1]] ** 2, abs(ky[p[0]]), abs(kx[p[1]])))
    return inds[:max_modes]


@dataclass
class Dct2Decomposer:
    max_modes: int = 64
    name: str = "dct2"
    compatible_domains: tuple[str, ...] = ("rectangle",)
    domain: DomainSpec | None = None
    indices: list[tuple[int, int]] | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Dct2Decomposer":
        return cls(max_modes=int(cfg.get("max_modes", 64)), name=cfg.get("name", "dct2"))

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "Dct2Decomposer":
        if not check_domain(self.name, self.compatible_domains, domain):
            raise ValueError(f"{self.name} is not compatible with domain={domain.name}")
        self.domain = domain
        self.indices = zigzag_indices(*domain.shape, self.max_modes)
        return self

    def _coeff(self, field: np.ndarray) -> np.ndarray:
        if self.indices is None:
            raise RuntimeError("decomposer is not fitted")
        coeffs = []
        arr = np.nan_to_num(field, nan=0.0)
        for frame in arr:
            c = dctn(frame, norm="ortho")
            coeffs.append([c[iy, ix] for iy, ix in self.indices])
        return np.asarray(coeffs, dtype=float)

    def _recon(self, coeff: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.indices is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        k = min(k or coeff.shape[1], len(self.indices), coeff.shape[1])
        out = []
        for row in coeff:
            c = np.zeros(self.domain.shape, dtype=float)
            for val, (iy, ix) in zip(row[:k], self.indices[:k]):
                c[iy, ix] = val
            frame = idctn(c, norm="ortho")
            frame[~self.domain.mask] = np.nan
            out.append(frame)
        return np.stack(out, axis=0)

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff = self._coeff(sample.field)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, self._recon(coeff))

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        return self._recon(coeff, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        coeff = self._coeff(sample.field)
        return {int(k): self._recon(coeff, int(k)) for k in k_list if int(k) <= coeff.shape[1]}

    def coeff_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": len(self.indices or []), "is_complex": False, "complex_policy": "real"}

    def mode_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "indices": self.indices or []}


@dataclass
class Fft2Decomposer:
    max_modes: int = 64
    name: str = "fft2"
    compatible_domains: tuple[str, ...] = ("rectangle",)
    domain: DomainSpec | None = None
    indices: list[tuple[int, int]] | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Fft2Decomposer":
        return cls(max_modes=int(cfg.get("max_modes", 64)), name=cfg.get("name", "fft2"))

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "Fft2Decomposer":
        if not check_domain(self.name, self.compatible_domains, domain):
            raise ValueError(f"{self.name} is not compatible with domain={domain.name}")
        self.domain = domain
        self.indices = fft_indices(*domain.shape, self.max_modes)
        return self

    def _coeff(self, field: np.ndarray) -> np.ndarray:
        if self.indices is None:
            raise RuntimeError("decomposer is not fitted")
        coeffs = []
        arr = np.nan_to_num(field, nan=0.0)
        for frame in arr:
            c = np.fft.fft2(frame, norm="ortho")
            coeffs.append([c[iy, ix] for iy, ix in self.indices])
        return np.asarray(coeffs, dtype=complex)

    def _recon(self, coeff: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.indices is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        k = min(k or coeff.shape[1], len(self.indices), coeff.shape[1])
        out = []
        for row in coeff:
            c = np.zeros(self.domain.shape, dtype=complex)
            for val, (iy, ix) in zip(row[:k], self.indices[:k]):
                c[iy, ix] = val
            frame = np.fft.ifft2(c, norm="ortho").real
            frame[~self.domain.mask] = np.nan
            out.append(frame)
        return np.stack(out, axis=0)

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff = self._coeff(sample.field)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, self._recon(coeff))

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        return self._recon(coeff, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        coeff = self._coeff(sample.field)
        return {int(k): self._recon(coeff, int(k)) for k in k_list if int(k) <= coeff.shape[1]}

    def coeff_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": len(self.indices or []), "is_complex": True, "complex_policy": "real_imag"}

    def mode_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "indices": self.indices or []}


def zernike_radial(n: int, m: int, r: np.ndarray) -> np.ndarray:
    m = abs(m)
    if (n - m) % 2:
        return np.zeros_like(r)
    out = np.zeros_like(r, dtype=float)
    for j in range((n - m) // 2 + 1):
        num = (-1) ** j * factorial(n - j)
        den = factorial(j) * factorial((n + m) // 2 - j) * factorial((n - m) // 2 - j)
        out += (num / den) * r ** (n - 2 * j)
    return out


@dataclass
class ZernikeDecomposer:
    max_order: int = 10
    max_modes: int = 64
    name: str = "zernike"
    compatible_domains: tuple[str, ...] = ("disk",)
    domain: DomainSpec | None = None
    basis: np.ndarray | None = None  # [n_valid, K]
    labels: list[tuple[int, int, str]] | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ZernikeDecomposer":
        return cls(max_order=int(cfg.get("max_order", 10)), max_modes=int(cfg.get("max_modes", 64)), name=cfg.get("name", "zernike"))

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "ZernikeDecomposer":
        if not check_domain(self.name, self.compatible_domains, domain):
            raise ValueError(f"{self.name} is not compatible with domain={domain.name}")
        x = domain.x[domain.mask]
        y = domain.y[domain.mask]
        # Normalize by max radius in mask. The disk config should already be unit-like, but this is robust.
        x0 = np.nanmean(x)
        y0 = np.nanmean(y)
        rr = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
        rmax = np.nanmax(rr) or 1.0
        r = rr / rmax
        theta = np.arctan2(y - y0, x - x0)
        cols = []
        labels = []
        for n in range(self.max_order + 1):
            for m in range(0, n + 1):
                if (n - m) % 2:
                    continue
                R = zernike_radial(n, m, r)
                if m == 0:
                    cols.append(R)
                    labels.append((n, m, "cos"))
                else:
                    cols.append(R * np.cos(m * theta))
                    labels.append((n, m, "cos"))
                    cols.append(R * np.sin(m * theta))
                    labels.append((n, m, "sin"))
                if len(cols) >= self.max_modes:
                    break
            if len(cols) >= self.max_modes:
                break
        B = np.stack(cols[: self.max_modes], axis=1)
        # Orthonormalize numerically on the actual masked grid.
        Q, _ = np.linalg.qr(B)
        self.basis = Q[:, : min(self.max_modes, Q.shape[1])]
        self.labels = labels[: self.basis.shape[1]]
        self.domain = domain
        return self

    def _coeff(self, field: np.ndarray) -> np.ndarray:
        if self.basis is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        X = np.nan_to_num(flatten_field(field, self.domain), nan=0.0)
        return (self.basis.T @ X).T

    def _recon(self, coeff: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.basis is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        k = min(k or coeff.shape[1], self.basis.shape[1], coeff.shape[1])
        X_hat = self.basis[:, :k] @ coeff[:, :k].T
        return unflatten_matrix(X_hat, self.domain)

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff = self._coeff(sample.field)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, self._recon(coeff))

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        return self._recon(coeff, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        coeff = self._coeff(sample.field)
        return {int(k): self._recon(coeff, int(k)) for k in k_list if int(k) <= coeff.shape[1]}

    def coeff_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": 0 if self.basis is None else self.basis.shape[1], "is_complex": False, "complex_policy": "real"}

    def mode_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "labels": self.labels or []}


@register_decomposer("dct2")
def _dct_factory(cfg: dict[str, Any]) -> Dct2Decomposer:
    return Dct2Decomposer.from_config(cfg)


@register_decomposer("fft2")
def _fft_factory(cfg: dict[str, Any]) -> Fft2Decomposer:
    return Fft2Decomposer.from_config(cfg)


@register_decomposer("zernike")
def _zernike_factory(cfg: dict[str, Any]) -> ZernikeDecomposer:
    return ZernikeDecomposer.from_config(cfg)
