from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from nsmd.core.types import DecompResult, DomainSpec, SequenceDataset, SequenceSample


class DecomposerProtocol(Protocol):
    name: str
    compatible_domains: tuple[str, ...]

    def fit(self, dataset: SequenceDataset, domain: DomainSpec) -> "DecomposerProtocol": ...
    def transform(self, sample: SequenceSample) -> DecompResult: ...
    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict[str, Any], k: int | None = None) -> np.ndarray: ...
    def rank_sweep(self, sample: SequenceSample, k_list: list[int]) -> dict[int, np.ndarray]: ...
    def coeff_meta(self) -> dict[str, Any]: ...
    def mode_meta(self) -> dict[str, Any]: ...


def check_domain(name: str, compatible: tuple[str, ...], domain: DomainSpec) -> bool:
    return "all" in compatible or domain.name in compatible
