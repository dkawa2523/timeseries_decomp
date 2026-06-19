from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import distance_transform_edt
from scipy.signal import savgol_filter

from nsmd.core.types import SequenceDataset, SequenceSample


def _as_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def fill_nearest_2d(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = arr.copy()
    bad = ~np.isfinite(out)
    bad |= ~valid_mask
    out[~valid_mask] = np.nan
    fill_target = np.isnan(out) & valid_mask
    if not fill_target.any():
        return out
    finite = np.isfinite(out) & valid_mask
    if not finite.any():
        out[valid_mask] = 0.0
        return out
    # For every missing pixel, find nearest finite pixel.
    _, inds = distance_transform_edt(~finite, return_indices=True)
    out[fill_target] = out[tuple(ind[fill_target] for ind in inds)]
    return out


@dataclass
class ModePreprocessPipeline:
    steps: list[dict[str, Any]]
    name: str = "basic"
    state: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Any) -> "ModePreprocessPipeline":
        d = _as_dict(cfg)
        return cls(steps=list(d.get("steps", [])), name=d.get("name", "basic"))

    def fit(self, dataset: SequenceDataset) -> "ModePreprocessPipeline":
        # Only train samples contribute to train-dependent state.
        train = dataset.by_split("train") or dataset.samples
        for step in self.steps:
            if step.get("name") == "subtract" and step.get("mode") == "train_mean_field":
                mask = dataset.domain.mask
                train_values = np.concatenate([s.field[:, mask] for s in train], axis=0)
                finite = np.isfinite(train_values)
                counts = finite.sum(axis=0)
                sums = np.nansum(train_values, axis=0)
                mean_valid = np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)
                mean = np.full(dataset.domain.shape, np.nan, dtype=float)
                mean[mask] = mean_valid
                mean = fill_nearest_2d(mean, dataset.domain.mask)
                self.state["train_mean_field"] = mean
        return self

    def transform_sample(self, sample: SequenceSample) -> SequenceSample:
        f = sample.field.astype(float).copy()
        add_back = np.zeros(sample.domain.shape, dtype=float)
        meta = {"preprocess": {"name": self.name, "steps": self.steps}}
        for step in self.steps:
            name = step.get("name")
            if name == "apply_mask":
                f[:, ~sample.domain.mask] = np.nan
            elif name == "fill_missing":
                for i in range(f.shape[0]):
                    f[i] = fill_nearest_2d(f[i], sample.domain.mask)
            elif name == "subtract":
                mode = step.get("mode", "train_mean_field")
                if mode == "train_mean_field":
                    m = self.state.get("train_mean_field")
                    if m is None:
                        raise RuntimeError("ModePreprocessPipeline must be fit before transform")
                    f = f - m[None, :, :]
                    add_back = add_back + m
                elif mode == "temporal_mean":
                    m = np.nanmean(f, axis=0)
                    f = f - m[None, :, :]
                    add_back = add_back + m
                elif mode == "initial":
                    m = f[0].copy()
                    f = f - m[None, :, :]
                    add_back = add_back + m
                elif mode in {"none", None}:
                    pass
                else:
                    raise ValueError(f"Unknown subtract mode: {mode}")
            elif name == "temporal_smooth":
                method = step.get("method", "savgol")
                if method == "savgol" and f.shape[0] >= 5:
                    win = int(step.get("window", 5))
                    if win % 2 == 0:
                        win += 1
                    win = min(win, f.shape[0] if f.shape[0] % 2 else f.shape[0] - 1)
                    if win >= 3:
                        f = savgol_filter(f, window_length=win, polyorder=int(step.get("polyorder", 2)), axis=0)
            elif name in {"grid_interpolate", "time_resample", "boundary_extend"}:
                # Grid interpolation is already handled in the CSV loader for this MVP.
                continue
            else:
                raise ValueError(f"Unknown mode preprocess step: {name}")
        f[:, ~sample.domain.mask] = np.nan
        meta["preprocess"]["add_back"] = add_back
        return sample.copy_with_field(f, meta)

    def transform(self, dataset: SequenceDataset) -> SequenceDataset:
        samples = [self.transform_sample(s) for s in dataset.samples]
        return SequenceDataset(samples=samples, condition_cols=dataset.condition_cols, domain=dataset.domain, meta=dict(dataset.meta))

    def inverse_sample(self, sample: SequenceSample, field: np.ndarray) -> np.ndarray:
        add_back = sample.meta.get("preprocess", {}).get("add_back")
        out = np.asarray(field).copy()
        if add_back is not None:
            out = out + np.asarray(add_back)[None, :, :]
        out[:, ~sample.domain.mask] = np.nan
        return out
