from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nsmd.core.array import flatten_field, unflatten_matrix
from nsmd.core.registry import register_decomposer
from nsmd.core.types import DecompResult, DomainSpec, SequenceDataset, SequenceSample


@dataclass
class DmdExactDecomposer:
    rank: int = 24
    name: str = "dmd_exact"
    compatible_domains: tuple[str, ...] = ("all",)
    modes: np.ndarray | None = None       # [n_valid, rank], complex
    eigs: np.ndarray | None = None        # [rank], complex
    domain: DomainSpec | None = None
    note: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "DmdExactDecomposer":
        return cls(rank=int(cfg.get("rank", 24)), name=cfg.get("name", "dmd_exact"))

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "DmdExactDecomposer":
        pairs_x = []
        pairs_y = []
        train = dataset.by_split("train") or dataset.samples
        for s in train:
            Xs = np.nan_to_num(flatten_field(s.field, domain), nan=0.0)
            if Xs.shape[1] >= 2:
                pairs_x.append(Xs[:, :-1])
                pairs_y.append(Xs[:, 1:])
        if not pairs_x:
            raise ValueError("DMD requires at least two time snapshots")
        X = np.concatenate(pairs_x, axis=1)
        Y = np.concatenate(pairs_y, axis=1)
        U, S, Vh = np.linalg.svd(X, full_matrices=False)
        r = min(self.rank, np.sum(S > 1e-12), U.shape[1])
        U_r = U[:, :r]
        S_r = S[:r]
        V_r = Vh.conj().T[:, :r]
        A_tilde = U_r.conj().T @ Y @ V_r @ np.diag(1.0 / S_r)
        eigs, W = np.linalg.eig(A_tilde)
        modes = Y @ V_r @ np.diag(1.0 / S_r) @ W
        self.modes = modes[:, :r]
        self.eigs = eigs[:r]
        self.domain = domain
        return self

    def _coeff(self, field: np.ndarray) -> np.ndarray:
        if self.modes is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        X = np.nan_to_num(flatten_field(field, self.domain), nan=0.0)
        coeff, *_ = np.linalg.lstsq(self.modes, X, rcond=None)
        return coeff.T

    def _recon_from_coeff(self, coeff: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.modes is None or self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        k = min(k or coeff.shape[1], self.modes.shape[1], coeff.shape[1])
        X_hat = self.modes[:, :k] @ coeff[:, :k].T
        return unflatten_matrix(X_hat.real, self.domain)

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
        r = 0 if self.modes is None else self.modes.shape[1]
        return {"decomposer": self.name, "rank": r, "is_complex": True, "complex_policy": "real_imag"}

    def mode_meta(self) -> dict[str, Any]:
        return {
            "decomposer": self.name,
            "rank": 0 if self.modes is None else self.modes.shape[1],
            "eigs_real": [] if self.eigs is None else self.eigs.real.tolist(),
            "eigs_imag": [] if self.eigs is None else self.eigs.imag.tolist(),
            "note": self.note,
        }


@dataclass
class WindowedDmdDecomposer:
    rank: int = 12
    window_length: int = 12
    stride: int = 6
    name: str = "windowed_dmd"
    compatible_domains: tuple[str, ...] = ("all",)
    models: list[DmdExactDecomposer] = field(default_factory=list)
    windows: list[tuple[int, int]] = field(default_factory=list)
    domain: DomainSpec | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "WindowedDmdDecomposer":
        w = cfg.get("window", {}) or {}
        return cls(rank=int(cfg.get("rank", 12)), window_length=int(w.get("length", 12)), stride=int(w.get("stride", 6)), name=cfg.get("name", "windowed_dmd"))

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

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "WindowedDmdDecomposer":
        train = dataset.by_split("train") or dataset.samples
        self.domain = domain
        self.windows = self._make_windows(len(train[0].time))
        self.models = []
        for i, (a, b) in enumerate(self.windows):
            sub_samples = [s.copy_with_field(s.field[a:b], {}) for s in train]
            sub_ds = SequenceDataset(sub_samples, dataset.condition_cols, domain, dataset.meta)
            model = DmdExactDecomposer(rank=self.rank, name=f"{self.name}_w{i}").fit(sub_ds, domain)
            self.models.append(model)
        return self

    def _coeff_and_recon(self, sample: SequenceSample, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.domain is None:
            raise RuntimeError("decomposer is not fitted")
        T = len(sample.time)
        coeff = np.zeros((T, self.rank), dtype=complex)
        recon = np.zeros_like(sample.field, dtype=float)
        counts = np.zeros(T, dtype=float)
        for model, (a, b) in zip(self.models, self.windows):
            part = sample.copy_with_field(sample.field[a:b], {})
            c = model._coeff(part.field)
            r = model._recon_from_coeff(c, k=k)
            kk = min(coeff.shape[1], c.shape[1])
            coeff[a:b, :kk] += c[:, :kk]
            recon[a:b] += np.nan_to_num(r)
            counts[a:b] += 1.0
        counts[counts == 0] = 1.0
        coeff /= counts[:, None]
        recon /= counts[:, None, None]
        recon[:, ~self.domain.mask] = np.nan
        return coeff, recon

    def transform(self, sample: SequenceSample) -> DecompResult:
        coeff, recon = self._coeff_and_recon(sample)
        return DecompResult(sample.sample_id, sample.split, dict(sample.cond), sample.time.copy(), coeff, recon, {"windows": self.windows})

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray:
        if not self.models:
            raise RuntimeError("decomposer is not fitted")
        return self.models[0].inverse_transform(coeff, sample_meta=sample_meta, k=k)

    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]:
        return {int(k): self._coeff_and_recon(sample, k=int(k))[1] for k in k_list if int(k) <= self.rank}

    def coeff_meta(self) -> dict[str, Any]:
        return {"decomposer": self.name, "rank": self.rank, "is_complex": True, "complex_policy": "real_imag", "windowed": True}

    def mode_meta(self) -> dict[str, Any]:
        eigs = []
        for m in self.models:
            if m.eigs is not None:
                eigs.append({"real": m.eigs.real.tolist(), "imag": m.eigs.imag.tolist()})
        return {"decomposer": self.name, "rank": self.rank, "windows": self.windows, "eigs_by_window": eigs}


@register_decomposer("dmd_exact")
def _dmd_exact(cfg: dict[str, Any]) -> DmdExactDecomposer:
    return DmdExactDecomposer.from_config(cfg)


@register_decomposer("dmd_optimized")
def _dmd_opt(cfg: dict[str, Any]) -> DmdExactDecomposer:
    # Lightweight MVP fallback. If PyDMD is available, this can be replaced by an adapter without changing callers.
    d = DmdExactDecomposer.from_config(cfg)
    d.note = "MVP fallback: exact DMD implementation used for optimized DMD config."
    return d


@register_decomposer("bop_dmd")
def _bop(cfg: dict[str, Any]) -> DmdExactDecomposer:
    d = DmdExactDecomposer.from_config(cfg)
    d.note = "MVP fallback: exact DMD implementation used for BOP-DMD config."
    return d


@register_decomposer("windowed_dmd")
def _windowed(cfg: dict[str, Any]) -> WindowedDmdDecomposer:
    return WindowedDmdDecomposer.from_config(cfg)


@register_decomposer("mrdmd")
def _mrdmd(cfg: dict[str, Any]) -> WindowedDmdDecomposer:
    # Small practical approximation for MVP: hierarchical mrDMD can be added behind this registry name later.
    wcfg = dict(cfg)
    wcfg["name"] = "mrdmd"
    wcfg.setdefault("window", {"length": 12, "stride": 6})
    return WindowedDmdDecomposer.from_config(wcfg)
