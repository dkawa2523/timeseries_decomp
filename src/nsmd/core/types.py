from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DomainSpec:
    name: str
    x: np.ndarray              # [ny, nx]
    y: np.ndarray              # [ny, nx]
    mask: np.ndarray           # [ny, nx], bool
    weights: np.ndarray        # [ny, nx], float
    meta: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.mask.shape

    @property
    def n_valid(self) -> int:
        return int(self.mask.sum())


@dataclass
class SequenceSample:
    sample_id: str
    split: str
    cond: dict[str, float]
    time: np.ndarray           # [T]
    field: np.ndarray          # [T, ny, nx]
    domain: DomainSpec
    meta: dict[str, Any] = dc_field(default_factory=dict)

    def copy_with_field(self, field: np.ndarray, meta_update: dict[str, Any] | None = None) -> "SequenceSample":
        meta = dict(self.meta)
        if meta_update:
            meta.update(meta_update)
        return SequenceSample(
            sample_id=self.sample_id,
            split=self.split,
            cond=dict(self.cond),
            time=self.time.copy(),
            field=field,
            domain=self.domain,
            meta=meta,
        )


@dataclass
class SequenceDataset:
    samples: list[SequenceSample]
    condition_cols: list[str]
    domain: DomainSpec
    meta: dict[str, Any] = dc_field(default_factory=dict)

    def by_split(self, split: str) -> list[SequenceSample]:
        return [s for s in self.samples if s.split == split]

    def splits(self) -> list[str]:
        return sorted({s.split for s in self.samples})


@dataclass
class DecompResult:
    sample_id: str
    split: str
    cond: dict[str, float]
    time: np.ndarray
    coeff: np.ndarray
    recon: np.ndarray | None
    diagnostics: dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class RunContext:
    run_dir: Path
    cfg: Any
