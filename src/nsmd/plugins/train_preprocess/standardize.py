from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from nsmd.core.registry import register_train_preprocess


def add_time_features(base_X: np.ndarray, time: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = []
    names = []
    for f in feature_names:
        if f == "t":
            cols.append(time)
            names.append("t")
        elif f == "t2":
            cols.append(time**2)
            names.append("t2")
        elif f == "sin_2pi_t":
            cols.append(np.sin(2 * np.pi * time))
            names.append("sin_2pi_t")
        elif f == "cos_2pi_t":
            cols.append(np.cos(2 * np.pi * time))
            names.append("cos_2pi_t")
        else:
            raise ValueError(f"Unknown time feature: {f}")
    if not cols:
        return base_X, []
    return np.column_stack([base_X, *cols]), names


@dataclass
class StandardizeKPreprocess:
    k: int = 24
    mode_selection: str = "prefix"
    mode_indices: list[int] | None = None
    scale_X: bool = True
    scale_Y: bool = True
    complex_policy: str = "real_imag"
    time_features: list[str] = field(default_factory=lambda: ["t"])
    name: str = "standardize_k"
    x_scaler: StandardScaler | None = None
    y_scaler: StandardScaler | None = None
    is_complex: bool = False
    target_dim_complex: int = 0
    n_input_modes: int = 0
    selected_mode_indices: list[int] = field(default_factory=list)
    condition_cols: list[str] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._ensure_state()

    def _ensure_state(self) -> None:
        defaults = {
            "mode_selection": "prefix",
            "mode_indices": None,
            "n_input_modes": 0,
            "selected_mode_indices": [],
            "condition_cols": [],
            "feature_names": [],
        }
        for name, value in defaults.items():
            if not hasattr(self, name):
                setattr(self, name, value)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "StandardizeKPreprocess":
        return cls(
            k=int(cfg.get("k", 24)),
            mode_selection=str(cfg.get("mode_selection", "prefix")),
            mode_indices=[int(i) for i in cfg["mode_indices"]] if cfg.get("mode_indices") is not None else None,
            scale_X=bool(cfg.get("scale_X", True)),
            scale_Y=bool(cfg.get("scale_Y", True)),
            complex_policy=cfg.get("complex_policy", "real_imag"),
            time_features=list(cfg.get("time_features", ["t"])),
            name=cfg.get("name", "standardize_k"),
        )

    def build_X(self, cond_matrix: np.ndarray, time: np.ndarray, condition_cols: list[str]) -> np.ndarray:
        self._ensure_state()
        X, time_names = add_time_features(cond_matrix, time, self.time_features)
        self.condition_cols = list(condition_cols)
        self.feature_names = [*condition_cols, *time_names]
        return X

    def _resolve_mode_indices(self, coeff: np.ndarray, *, fit: bool) -> list[int]:
        self._ensure_state()
        n_modes = int(coeff.shape[1])
        if fit:
            self.n_input_modes = n_modes
            if self.mode_indices is not None:
                selected = [i for i in self.mode_indices if 0 <= int(i) < n_modes]
            elif self.mode_selection == "prefix":
                selected = list(range(min(self.k, n_modes)))
            elif self.mode_selection == "coeff_rms":
                score = np.sqrt(np.nanmean(np.abs(coeff) ** 2, axis=0))
                selected = np.argsort(score)[::-1][: min(self.k, n_modes)].tolist()
            else:
                raise ValueError(f"Unknown mode_selection: {self.mode_selection}")
            if not selected:
                raise ValueError("No valid mode indices selected for training")
            self.selected_mode_indices = [int(i) for i in selected]
        if not self.selected_mode_indices:
            return list(range(min(self.k, n_modes)))
        return [i for i in self.selected_mode_indices if i < n_modes]

    def select_coeff_columns(self, coeff: np.ndarray) -> np.ndarray:
        indices = self._resolve_mode_indices(coeff, fit=False)
        return coeff[:, indices]

    def _pack_Y(self, coeff: np.ndarray, *, fit: bool = False) -> np.ndarray:
        c = coeff[:, self._resolve_mode_indices(coeff, fit=fit)]
        self.target_dim_complex = c.shape[1]
        self.is_complex = np.iscomplexobj(c)
        if self.is_complex:
            if self.complex_policy != "real_imag":
                raise ValueError("Only complex_policy=real_imag is supported in MVP")
            return np.column_stack([c.real, c.imag])
        return c.astype(float)

    def _unpack_Y(self, packed: np.ndarray) -> np.ndarray:
        if self.is_complex:
            k = self.target_dim_complex
            compact = packed[:, :k] + 1j * packed[:, k : 2 * k]
            return self._expand_compact_coeff(compact)
        return self._expand_compact_coeff(packed)

    def _expand_compact_coeff(self, compact: np.ndarray) -> np.ndarray:
        self._ensure_state()
        n_modes = self.n_input_modes or max(self.selected_mode_indices, default=-1) + 1 or compact.shape[1]
        dtype = complex if np.iscomplexobj(compact) or self.is_complex else float
        full = np.zeros((compact.shape[0], n_modes), dtype=dtype)
        indices = self.selected_mode_indices or list(range(compact.shape[1]))
        full[:, indices[: compact.shape[1]]] = compact
        return full

    def fit_transform(self, X: np.ndarray, coeff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Y = self._pack_Y(coeff, fit=True)
        if self.scale_X:
            self.x_scaler = StandardScaler().fit(X)
            X = self.x_scaler.transform(X)
        if self.scale_Y:
            self.y_scaler = StandardScaler().fit(Y)
            Y = self.y_scaler.transform(Y)
        return X, Y

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        return self.x_scaler.transform(X) if self.x_scaler is not None else X

    def transform_Y(self, coeff: np.ndarray) -> np.ndarray:
        Y = self._pack_Y(coeff, fit=False)
        return self.y_scaler.transform(Y) if self.y_scaler is not None else Y

    def inverse_transform_Y(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        if self.y_scaler is not None:
            Y = self.y_scaler.inverse_transform(Y)
        return self._unpack_Y(Y)

    def meta(self) -> dict[str, Any]:
        self._ensure_state()
        return {
            "name": self.name,
            "k": self.k,
            "mode_selection": self.mode_selection,
            "selected_mode_indices": self.selected_mode_indices,
            "scale_X": self.scale_X,
            "scale_Y": self.scale_Y,
            "complex_policy": self.complex_policy,
            "is_complex": self.is_complex,
            "target_dim_complex": self.target_dim_complex,
            "feature_names": self.feature_names,
        }


@register_train_preprocess("standardize_k")
def _std_k(cfg: dict[str, Any]) -> StandardizeKPreprocess:
    return StandardizeKPreprocess.from_config(cfg)


@register_train_preprocess("standardize_k_time_features")
def _std_k_time(cfg: dict[str, Any]) -> StandardizeKPreprocess:
    return StandardizeKPreprocess.from_config(cfg)
