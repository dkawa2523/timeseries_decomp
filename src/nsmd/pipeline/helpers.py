from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nsmd.core.array import rel_l2
from nsmd.core.config import load_group
from nsmd.core.registry import create_decomposer, create_model, create_train_preprocess
from nsmd.core.types import DecompResult, DomainSpec, SequenceSample


def load_decomposer_config(name: str) -> Any:
    return load_group("decompose", name)


def load_preprocess_config(name: str) -> Any:
    return load_group("mode_preprocess", name)


def load_model_config(name: str) -> Any:
    return load_group("model", name)


def add_back_from_meta(field: np.ndarray, sample_meta: dict[str, Any], domain: DomainSpec) -> np.ndarray:
    out = np.asarray(field).copy()
    add_back = sample_meta.get("preprocess", {}).get("add_back")
    if add_back is not None:
        out = out + np.asarray(add_back)[None, :, :]
    out[:, ~domain.mask] = np.nan
    return out


def coeff_rows_from_results(results: list[dict[str, Any]], condition_cols: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    cond_rows = []
    coeff_rows = []
    sample_ids = []
    times = []
    splits = []
    for r in results:
        cond_vec = np.array([r["cond"][c] for c in condition_cols], dtype=float)
        coeff = r["coeff"]
        for i, t in enumerate(r["time"]):
            cond_rows.append(cond_vec)
            coeff_rows.append(coeff[i])
            sample_ids.append(r["sample_id"])
            times.append(float(t))
            splits.append(r["split"])
    return np.asarray(cond_rows), np.asarray(coeff_rows), sample_ids, np.asarray(times), np.asarray(splits)


def build_query_X(preproc: Any, cond: dict[str, float], condition_cols: list[str], time: np.ndarray) -> np.ndarray:
    cond_matrix = np.tile(np.array([[cond[c] for c in condition_cols]], dtype=float), (len(time), 1))
    return preproc.build_X(cond_matrix, time, condition_cols)


def safe_mean(values: list[float]) -> float:
    vals = [v for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def write_field_csv(path: Path, x: np.ndarray, y: np.ndarray, time: np.ndarray, field: np.ndarray, value_col: str = "f_pred") -> None:
    rows = []
    mask = np.isfinite(field[0])
    xv = x[mask]
    yv = y[mask]
    for ti, t in enumerate(time):
        fv = field[ti][mask]
        rows.append(pd.DataFrame({"x": xv, "y": yv, "t": float(t), value_col: fv}))
    out = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
