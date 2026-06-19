from __future__ import annotations

import numpy as np

from nsmd.core.types import DomainSpec
from nsmd.pipeline.mode_sets import build_mode_set_rows, parse_mode_indices, selection_split


class FakeLinearDecomposer:
    def __init__(self) -> None:
        self.name = "fake_dmd"
        self.modes = np.zeros((3, 1, 3), dtype=float)
        self.modes[0, 0, 0] = 1.0
        self.modes[1, 0, 1] = 1.0
        self.modes[2, 0, 2] = 1.0

    def inverse_transform(self, coeff: np.ndarray, *, sample_meta: dict, k: int | None = None) -> np.ndarray:
        return np.tensordot(coeff, self.modes, axes=(1, 0))


def _domain() -> DomainSpec:
    x = np.arange(3, dtype=float)[None, :]
    y = np.zeros((1, 3), dtype=float)
    mask = np.ones((1, 3), dtype=bool)
    return DomainSpec("fake", x=x, y=y, mask=mask, weights=np.ones_like(x), meta={})


def _result(sample_id: str, split: str, coeff_row: list[float]) -> dict:
    coeff = np.asarray([coeff_row], dtype=float)
    field = FakeLinearDecomposer().inverse_transform(coeff, sample_meta={})
    return {
        "sample_id": sample_id,
        "split": split,
        "cond": {},
        "time": np.asarray([0.0]),
        "coeff": coeff,
        "true_field": field,
        "sample_meta": {},
    }


def test_field_greedy_uses_val_not_test_for_selection():
    results = [
        _result("val_case", "val", [0.0, 0.0, 10.0]),
        _result("test_case", "test", [10.0, 0.0, 0.0]),
    ]
    rows = build_mode_set_rows(
        "fake_dmd",
        results,
        FakeLinearDecomposer(),
        _domain(),
        k_list=[1],
        greedy_k_list=[1],
    )
    assert selection_split(results) == "val"
    greedy = next(row for row in rows if row["mode_set"] == "field_greedy_1")
    assert parse_mode_indices(greedy["selected_mode_indices"]) == [2]
    assert greedy["recommended"] is True

