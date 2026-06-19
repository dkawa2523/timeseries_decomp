from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


DEFAULT_METRIC_COLS = ["rel_l2", "rmse", "mae", "max_abs", "boundary_rel_l2", "interior_rel_l2"]


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def summarize_metrics(
    df: pd.DataFrame,
    *,
    metric_cols: list[str] | None = None,
    prefix: str = "",
) -> dict[str, float]:
    if df.empty:
        return {}
    metrics = metric_cols or DEFAULT_METRIC_COLS
    out: dict[str, float] = {}
    target = df
    for col in metrics:
        if col in target:
            key = f"{prefix}{col}"
            out[f"{key}_mean"] = float(target[col].mean())
            out[f"{key}_p95"] = float(target[col].quantile(0.95))
    return out


def target_split_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "split" not in df:
        return df
    return df[df["split"] == "test"] if "test" in set(df["split"]) else df


def regime_rows_from_time_metrics(
    time_df: pd.DataFrame,
    eval_cfg: Any,
    *,
    entity_col: str,
    metric_col: str = "rel_l2",
) -> list[dict[str, Any]]:
    if time_df.empty or "t" not in time_df or metric_col not in time_df:
        return []
    cfg = _cfg_to_dict(eval_cfg)
    regimes = cfg.get("regimes", {}) or {}
    if not regimes.get("enabled", False):
        return []
    intervals = regimes.get("intervals", {}) or {}
    rows: list[dict[str, Any]] = []
    base_cols = [entity_col, "split"]
    if "sample_id" in time_df:
        base_cols.append("sample_id")
    for name, bounds in intervals.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        part = time_df[(time_df["t"] >= lo) & (time_df["t"] <= hi)]
        if part.empty:
            continue
        for keys, group in part.groupby(base_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(base_cols, keys))
            row.update(
                {
                    "regime": str(name),
                    "t_start": lo,
                    "t_stop": hi,
                    f"{metric_col}_mean": float(group[metric_col].mean()),
                    f"{metric_col}_p95": float(group[metric_col].quantile(0.95)),
                    "n_time": int(len(group)),
                }
            )
            rows.append(row)
    return rows


def apply_threshold_status(df: pd.DataFrame, eval_cfg: Any, metric_col: str = "rel_l2") -> pd.DataFrame:
    if df.empty or metric_col not in df:
        return df
    cfg = _cfg_to_dict(eval_cfg)
    thresholds = (cfg.get("thresholds", {}) or {}).get(metric_col)
    out = df.copy()
    if not thresholds or len(thresholds) < 2:
        return out
    warn, fail = float(thresholds[0]), float(thresholds[1])
    out[f"{metric_col}_status"] = "OK"
    out.loc[out[metric_col] > warn, f"{metric_col}_status"] = "WARN"
    out.loc[out[metric_col] > fail, f"{metric_col}_status"] = "FAIL"
    return out


def sort_leaderboard(df: pd.DataFrame, primary_metric: str, entity_col: str) -> pd.DataFrame:
    if df.empty or primary_metric not in df or "status" not in df:
        return df
    ok = df[df["status"] == "OK"].copy()
    rest = df[df["status"] != "OK"].copy()
    if not ok.empty:
        ok = ok.sort_values(primary_metric, kind="stable")
    return pd.concat([ok, rest], ignore_index=True)


def select_best(df: pd.DataFrame, primary_metric: str, entity_col: str) -> str | None:
    ordered = sort_leaderboard(df, primary_metric, entity_col)
    if ordered.empty or entity_col not in ordered:
        return None
    ok = ordered[ordered["status"] == "OK"] if "status" in ordered else ordered
    if ok.empty:
        return None
    return str(ok.iloc[0][entity_col])


def diagnostics_from_meta(coeff_meta: dict[str, Any], mode_meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "decomposer": coeff_meta.get("decomposer") or mode_meta.get("decomposer"),
        "rank": coeff_meta.get("rank"),
        "is_complex": coeff_meta.get("is_complex", False),
        "complex_policy": coeff_meta.get("complex_policy", "real"),
    }
    if coeff_meta.get("windowed") or "windows" in mode_meta:
        out["windowed"] = True
        out["inverse_note"] = "Learned-coefficient inverse uses the first window basis approximation."
    note = mode_meta.get("note")
    if note:
        out["method_note"] = note
    if "singular_values" in mode_meta:
        vals = mode_meta.get("singular_values") or []
        out["singular_value_count"] = len(vals)
        if vals:
            out["first_singular_value"] = vals[0]
    if "eigs_real" in mode_meta:
        out["eigenvalue_count"] = len(mode_meta.get("eigs_real") or [])
    return out
