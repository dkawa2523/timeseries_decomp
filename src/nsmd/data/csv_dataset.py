from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.interpolate import griddata

from nsmd.core.types import DomainSpec, SequenceDataset, SequenceSample


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def _resolve_path(path: str | Path, base: Path) -> Path:
    p = Path(str(path))
    return p if p.is_absolute() else base / p


def infer_condition_cols(df: pd.DataFrame, known_cols: set[str]) -> list[str]:
    cols: list[str] = []
    for c in df.columns:
        if c in known_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def _grid_one_time(frame: pd.DataFrame, x_col: str, y_col: str, v_col: str, domain: DomainSpec) -> np.ndarray:
    pts = frame[[x_col, y_col]].to_numpy(dtype=float)
    vals = frame[v_col].to_numpy(dtype=float)
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
    pts = pts[valid]
    vals = vals[valid]
    if len(vals) == 0:
        return np.full(domain.shape, np.nan)
    grid = griddata(pts, vals, (domain.x, domain.y), method="linear")
    if np.isnan(grid).any():
        nearest = griddata(pts, vals, (domain.x, domain.y), method="nearest")
        grid = np.where(np.isnan(grid), nearest, grid)
    grid = np.where(domain.mask, grid, np.nan)
    return grid.astype(float)


def _load_fixed_grid_sequence(
    fdf: pd.DataFrame,
    x_col: str,
    y_col: str,
    t_col: str,
    v_col: str,
    domain: DomainSpec,
) -> tuple[np.ndarray, np.ndarray] | None:
    n_points = domain.n_valid
    if n_points <= 0:
        return None
    times = np.array(sorted(fdf[t_col].dropna().unique()), dtype=float)
    if len(times) == 0 or len(fdf) != len(times) * n_points:
        return None

    first = fdf.iloc[:n_points]
    if not (
        np.allclose(first[x_col].to_numpy(dtype=float), domain.x[domain.mask])
        and np.allclose(first[y_col].to_numpy(dtype=float), domain.y[domain.mask])
    ):
        return None

    t_blocks = fdf[t_col].to_numpy(dtype=float).reshape(len(times), n_points)
    if not np.allclose(t_blocks[:, 0], times) or not np.allclose(t_blocks, t_blocks[:, :1]):
        return None

    values = fdf[v_col].to_numpy(dtype=float).reshape(len(times), n_points)
    field = np.full((len(times), *domain.shape), np.nan, dtype=float)
    field[:, domain.mask] = values
    return times, field


def load_csv_dataset(cfg: Any, domain: DomainSpec) -> SequenceDataset:
    d = _cfg_to_dict(cfg)
    condition_csv = Path(str(d["condition_csv"]))
    base_dir = condition_csv.parent
    cond_df = pd.read_csv(condition_csv)

    sample_id_col = d.get("sample_id_col", "sample_id")
    field_path_col = d.get("field_path_col", "field_csv")
    split_col = d.get("split_col", "split")
    schema = d.get("field_schema", {})
    x_col = schema.get("x_col", "x")
    y_col = schema.get("y_col", "y")
    t_col = schema.get("t_col", "t")
    v_col = schema.get("value_col", "f")

    required = {sample_id_col, field_path_col}
    missing = required - set(cond_df.columns)
    if missing:
        raise ValueError(f"condition_csv missing required columns: {sorted(missing)}")
    if cond_df[sample_id_col].isna().any():
        raise ValueError(f"condition_csv has empty sample ids in column: {sample_id_col}")
    duplicated = cond_df[sample_id_col][cond_df[sample_id_col].duplicated()].astype(str).unique().tolist()
    if duplicated:
        raise ValueError(f"condition_csv has duplicate sample_id values: {duplicated}")

    known = {sample_id_col, field_path_col, split_col, "domain_id", "device_id", "case_tag"}
    condition_cols = d.get("condition_cols") or infer_condition_cols(cond_df, known)
    condition_cols = list(condition_cols)
    missing_conditions = [c for c in condition_cols if c not in cond_df.columns]
    if missing_conditions:
        raise ValueError(f"condition_csv missing configured condition columns: {missing_conditions}")
    non_numeric = [c for c in condition_cols if not pd.api.types.is_numeric_dtype(cond_df[c])]
    if non_numeric:
        raise ValueError(f"condition columns must be numeric: {non_numeric}")
    if cond_df[condition_cols].isna().any().any():
        bad = [c for c in condition_cols if cond_df[c].isna().any()]
        raise ValueError(f"condition columns contain missing values: {bad}")

    samples: list[SequenceSample] = []
    quality_rows: list[dict[str, Any]] = []
    reference_times: np.ndarray | None = None
    for _, row in cond_df.iterrows():
        sample_id = str(row[sample_id_col])
        split = str(row[split_col]) if split_col in cond_df.columns else "train"
        fpath = _resolve_path(row[field_path_col], base_dir)
        if not fpath.exists():
            raise FileNotFoundError(f"field_csv not found for sample {sample_id}: {fpath}")
        fdf = pd.read_csv(fpath)
        for col in [x_col, y_col, t_col, v_col]:
            if col not in fdf.columns:
                raise ValueError(f"{fpath} missing required field column: {col}")
        fixed_grid = _load_fixed_grid_sequence(fdf, x_col, y_col, t_col, v_col, domain)
        if fixed_grid is not None:
            times, field = fixed_grid
            grid_mode = "fixed_grid_direct"
        else:
            times = np.array(sorted(fdf[t_col].dropna().unique()), dtype=float)
            fields = []
            for t in times:
                fields.append(_grid_one_time(fdf[fdf[t_col] == t], x_col, y_col, v_col, domain))
            field = np.stack(fields, axis=0) if fields else np.empty((0, *domain.shape))
            grid_mode = "scattered_griddata"
        time_grid_matches_reference = True
        if reference_times is None:
            reference_times = times.copy()
        elif len(times) != len(reference_times) or not np.allclose(times, reference_times):
            time_grid_matches_reference = False
        cond = {c: float(row[c]) for c in condition_cols}
        out_of_domain_rate = float(np.mean(~domain.mask)) if domain.mask.size else 0.0
        missing_rate = float(np.isnan(field[:, domain.mask]).mean()) if field.size else 1.0
        status = "OK"
        hints = []
        if missing_rate > 0.01:
            status = "WARN"
            hints.append("check sparse/irregular field points or domain bounds")
        if len(times) < 2:
            status = "FAIL"
            hints.append("provide at least two time snapshots")
        if not time_grid_matches_reference:
            status = "WARN" if status == "OK" else status
            hints.append("align time grids across samples for fair learning/comparison")
        quality_rows.append({
            "sample_id": sample_id,
            "split": split,
            "field_csv": str(fpath),
            "n_rows": int(len(fdf)),
            "n_time": int(len(times)),
            "missing_rate_after_grid": missing_rate,
            "out_of_domain_mask_rate": out_of_domain_rate,
            "t_min": float(times.min()) if len(times) else np.nan,
            "t_max": float(times.max()) if len(times) else np.nan,
            "time_grid_matches_reference": bool(time_grid_matches_reference),
            "grid_mode": grid_mode,
            "status": status,
            "recommendation": "; ".join(hints) if hints else "",
        })
        samples.append(SequenceSample(sample_id, split, cond, times, field, domain, meta={"field_csv": str(fpath)}))

    meta = {
        "condition_csv": str(condition_csv),
        "condition_cols": condition_cols,
        "quality": quality_rows,
    }
    return SequenceDataset(samples=samples, condition_cols=condition_cols, domain=domain, meta=meta)


def dataset_manifest(dataset: SequenceDataset) -> dict[str, Any]:
    return {
        "n_samples": len(dataset.samples),
        "splits": {sp: len(dataset.by_split(sp)) for sp in dataset.splits()},
        "condition_cols": dataset.condition_cols,
        "domain": {
            "name": dataset.domain.name,
            "shape": dataset.domain.shape,
            "n_valid": dataset.domain.n_valid,
        },
        "quality": dataset.meta.get("quality", []),
    }
