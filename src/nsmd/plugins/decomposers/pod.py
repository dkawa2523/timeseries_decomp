from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nsmd.core.array import flatten_field, masked_weights_vector, unflatten_matrix
from nsmd.core.registry import register_decomposer
from nsmd.core.types import DecompResult, DomainSpec, SequenceDataset, SequenceSample
from .base import check_domain


@dataclass
class PodSvdDecomposer:
    rank: int = 32
    use_weights: bool = False
    name: str = "pod_svd"
    compatible_domains: tuple[str, ...] = ("all",)
    modes_w: np.ndarray | None = None       # [n_valid, rank], orthonormal in weighted space
    weights_sqrt: np.ndarray | None = None  # [n_valid]
    singular_values: np.ndarray | None = None
    domain: DomainSpec | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "PodSvdDecomposer":
        return cls(rank=int(cfg.get("rank", 32)), use_weights=bool(cfg.get("use_weights", False)), name=cfg.get("name", "pod_svd"))

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "PodSvdDecomposer":
        if not check_domain(self.name, self.compatible_domains, domain):
            raise ValueError(f"{self.name} is not compatible with domain={domain.name}")
        train = dataset.by_split("train") or dataset.samples
        X = np.concatenate([flatten_field(s.field, domain) for s in train], axis=1)
        X = np.nan_to_num(X, nan=0.0)
        w = masked_weights_vector(domain)
        if not self.use_weights:
            w = np.ones_like(w)
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        U, S, _ = np.linalg.svd(Xw, full_matrices=False)
        r = min(self.rank, U.shape[1])
        self.modes_w = U[:, :r]
        self.weights_sqrt = sw
        self.singular_values = S[:r]
        self.domain = domain
        return self

    def _coeff(self, field: np.ndarray) -> np.ndarray:
        if self.modes_w is None or self.weights_sqrt is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        X = np.nan_to_num(flatten_field(field, self.domain), nan=0.0)
        Xw = X * self.weights_sqrt[:, None]
        return (self.modes_w.T @ Xw).T

    def _recon_from_coeff(self, coeff: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.modes_w is None or self.weights_sqrt is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        k = min(k or coeff.shape[1], self.modes_w.shape[1], coeff.shape[1])
        Xw_hat = self.modes_w[:, :k] @ coeff[:, :k].T
        X_hat = Xw_hat / self.weights_sqrt[:, None]
        return unflatten_matrix(X_hat, self.domain)

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff = self._coeff(sample.field)
        recon = self._recon_from_coeff(coeff)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, recon)

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        return self._recon_from_coeff(coeff, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        coeff = self._coeff(sample.field)
        return {int(k): self._recon_from_coeff(coeff, k=int(k)) for k in k_list if int(k) <= coeff.shape[1]}

    def coeff_meta(self) -> dict[str, Any]:
        r = 0 if self.modes_w is None else self.modes_w.shape[1]
        return {"decomposer": self.name, "rank": r, "is_complex": False, "complex_policy": "real"}

    def mode_meta(self) -> dict[str, Any]:
        return {
            "decomposer": self.name,
            "rank": 0 if self.modes_w is None else self.modes_w.shape[1],
            "singular_values": [] if self.singular_values is None else self.singular_values.tolist(),
            "use_weights": self.use_weights,
        }


@dataclass
class WindowedPodDecomposer:
    rank: int = 16
    window_length: int = 12
    stride: int = 6
    name: str = "windowed_pod"
    compatible_domains: tuple[str, ...] = ("all",)
    models: list[PodSvdDecomposer] = field(default_factory=list)
    windows: list[tuple[int, int]] = field(default_factory=list)
    domain: DomainSpec | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "WindowedPodDecomposer":
        w = cfg.get("window", {}) or {}
        return cls(rank=int(cfg.get("rank", 16)), window_length=int(w.get("length", 12)), stride=int(w.get("stride", 6)), name=cfg.get("name", "windowed_pod"))

    def _make_windows(self, T: int) -> list[tuple[int, int]]:
        if T <= self.window_length:
            return [(0, T)]
        wins = []
        start = 0
        while start < T:
            end = min(start + self.window_length, T)
            wins.append((start, end))
            if end == T:
                break
            start += self.stride
        return wins

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "WindowedPodDecomposer":
        train = dataset.by_split("train") or dataset.samples
        if not train:
            raise ValueError("empty dataset")
        self.windows = self._make_windows(len(train[0].time))
        self.models = []
        self.domain = domain
        for i, (a, b) in enumerate(self.windows):
            sub_samples = [s.copy_with_field(s.field[a:b], {}) for s in train]
            sub_ds = SequenceDataset(sub_samples, dataset.condition_cols, domain, dataset.meta)
            model = PodSvdDecomposer(rank=self.rank, use_weights=False, name=f"{self.name}_w{i}").fit(sub_ds, domain)
            self.models.append(model)
        return self

    def _coeff_and_recon(self, sample: SequenceSample, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        T = len(sample.time)
        coeff = np.zeros((T, self.rank), dtype=float)
        recon = np.full_like(sample.field, np.nan, dtype=float)
        counts = np.zeros(T, dtype=float)
        for model, (a, b) in zip(self.models, self.windows):
            part = sample.copy_with_field(sample.field[a:b], {})
            c = model._coeff(part.field)
            r = model._recon_from_coeff(c, k=k)
            kk = min(coeff.shape[1], c.shape[1])
            coeff[a:b, :kk] += c[:, :kk]
            recon[a:b] = np.where(np.isnan(recon[a:b]), 0.0, recon[a:b]) + np.nan_to_num(r)
            counts[a:b] += 1.0
        counts[counts == 0] = 1.0
        coeff = coeff / counts[:, None]
        recon = recon / counts[:, None, None]
        recon[:, ~self.domain.mask] = np.nan
        return coeff, recon

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff, recon = self._coeff_and_recon(sample)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, recon, {"windows": self.windows})

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        # Windowed POD has window-specific bases. For learned coeff inverse, use the first model as a stable approximation.
        # It keeps the API usable without introducing window labels into learning targets.
        if not self.models:
            raise RuntimeError("decomposer is not fitted")
        return self.models[0].inverse_transform(coeff, sample_meta=sample_meta, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        return {int(k): self._coeff_and_recon(sample, k=int(k))[1] for k in k_list if int(k) <= self.rank}

    def coeff_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": self.rank, "is_complex": False, "complex_policy": "real", "windowed": True}

    def mode_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": self.rank, "windows": self.windows}


@register_decomposer("pod_svd")
def _pod_factory(cfg: dict[str, Any]) -> PodSvdDecomposer:
    return PodSvdDecomposer.from_config(cfg)


@register_decomposer("masked_pod")
def _masked_pod_factory(cfg: dict[str, Any]) -> PodSvdDecomposer:
    cfg = dict(cfg)
    cfg["use_weights"] = False
    return PodSvdDecomposer.from_config(cfg)


@register_decomposer("weighted_pod")
def _weighted_pod_factory(cfg: dict[str, Any]) -> PodSvdDecomposer:
    cfg = dict(cfg)
    cfg["use_weights"] = True
    return PodSvdDecomposer.from_config(cfg)


@register_decomposer("windowed_pod")
def _windowed_pod_factory(cfg: dict[str, Any]) -> WindowedPodDecomposer:
    return WindowedPodDecomposer.from_config(cfg)
