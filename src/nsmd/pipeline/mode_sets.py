from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nsmd.core.types import DomainSpec
from nsmd.pipeline.helpers import add_back_from_meta
from nsmd.plugins.metrics.field import field_metrics


METRIC_COLS = ("rel_l2", "r2", "mse")
SPLITS = ("train", "val", "test")


def parse_mode_indices(value: Any) -> list[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    parsed = json.loads(text)
    return [int(v) for v in parsed]


def mode_indices_json(indices: list[int]) -> str:
    return json.dumps([int(i) for i in indices], separators=(",", ":"))


def selection_split(results: list[dict[str, Any]]) -> str | None:
    splits = {str(r.get("split", "")) for r in results}
    if "val" in splits:
        return "val"
    if "train" in splits:
        return "train"
    non_test = sorted(s for s in splits if s and s != "test")
    return non_test[0] if non_test else None


def mode_rank(results: list[dict[str, Any]]) -> int:
    widths = [np.asarray(r["coeff"]).shape[1] for r in results if "coeff" in r]
    return int(min(widths)) if widths else 0


def eligible_for_field_greedy(decomposer: Any) -> bool:
    # Windowed decomposers currently expose a learned inverse approximation; keep
    # greedy field-mode selection to single-basis decomposers for now.
    return not (hasattr(decomposer, "models") and hasattr(decomposer, "windows"))


def _reconstruct_with_modes(
    decomposer: Any,
    result: dict[str, Any],
    domain: DomainSpec,
    indices: list[int],
) -> np.ndarray:
    coeff = np.asarray(result["coeff"])
    selected = np.zeros_like(coeff)
    valid = [i for i in indices if 0 <= int(i) < coeff.shape[1]]
    if valid:
        selected[:, valid] = coeff[:, valid]
    recon_pre = decomposer.inverse_transform(selected, sample_meta=result.get("sample_meta", {}))
    return add_back_from_meta(recon_pre, result.get("sample_meta", {}), domain)


def _mean_metrics_for_results(
    decomposer: Any,
    results: list[dict[str, Any]],
    domain: DomainSpec,
    indices: list[int],
) -> dict[str, float]:
    rows = []
    for r in results:
        pred = _reconstruct_with_modes(decomposer, r, domain, indices)
        rows.append(field_metrics(r["true_field"], pred, domain))
    out: dict[str, float] = {}
    for col in METRIC_COLS:
        vals = [row[col] for row in rows if col in row and np.isfinite(row[col])]
        out[col] = float(np.mean(vals)) if vals else float("nan")
    return out


def _add_back_base(result: dict[str, Any], domain: DomainSpec) -> np.ndarray:
    base = np.zeros_like(result["true_field"], dtype=float)
    add_back = result.get("sample_meta", {}).get("preprocess", {}).get("add_back")
    if add_back is not None:
        base = base + np.asarray(add_back, dtype=float)[None, :, :]
    base[:, ~domain.mask] = np.nan
    return base


def _single_mode_contribution(
    decomposer: Any,
    result: dict[str, Any],
    domain: DomainSpec,
    mode_index: int,
) -> np.ndarray:
    coeff = np.asarray(result["coeff"])
    coeff_one = np.zeros_like(coeff)
    coeff_one[:, mode_index] = coeff[:, mode_index]
    contrib = np.asarray(decomposer.inverse_transform(coeff_one, sample_meta=result.get("sample_meta", {})), dtype=float)
    contrib[:, ~domain.mask] = 0.0
    return contrib


def _rel_l2(true: np.ndarray, pred: np.ndarray, domain: DomainSpec) -> float:
    mask = domain.mask
    y = np.asarray(true)[:, mask]
    p = np.asarray(pred)[:, mask]
    diff = y - p
    w = domain.weights[mask]
    num = np.sqrt(np.nansum(w[None, :] * diff**2))
    den = np.sqrt(np.nansum(w[None, :] * y**2)) + 1e-12
    return float(num / den)


def _greedy_cache(
    decomposer: Any,
    results: list[dict[str, Any]],
    domain: DomainSpec,
    rank: int,
) -> list[dict[str, Any]]:
    cached = []
    for r in results:
        cached.append(
            {
                "true": r["true_field"],
                "base": _add_back_base(r, domain),
                "contribs": [_single_mode_contribution(decomposer, r, domain, i) for i in range(rank)],
            }
        )
    return cached


def _cached_mean_rel_l2(cached: list[dict[str, Any]], indices: list[int], domain: DomainSpec) -> float:
    values = []
    for item in cached:
        pred = item["base"].copy()
        for idx in indices:
            pred = pred + item["contribs"][idx]
        pred[:, ~domain.mask] = np.nan
        values.append(_rel_l2(item["true"], pred, domain))
    return float(np.mean(values)) if values else float("nan")


def field_greedy_order(
    decomposer: Any,
    results: list[dict[str, Any]],
    domain: DomainSpec,
    *,
    k: int,
    selection_split_name: str,
    max_candidate_modes: int | None = None,
) -> list[int]:
    split_results = [r for r in results if str(r.get("split")) == selection_split_name]
    if not split_results:
        return []
    rank = mode_rank(split_results)
    if max_candidate_modes is not None:
        rank = min(rank, int(max_candidate_modes))
    candidates = list(range(rank))
    cached = _greedy_cache(decomposer, split_results, domain, rank)
    selected: list[int] = []
    for _ in range(min(int(k), len(candidates))):
        best_idx: int | None = None
        best_err = float("inf")
        for idx in candidates:
            err = _cached_mean_rel_l2(cached, [*selected, idx], domain)
            if np.isfinite(err) and err < best_err:
                best_err = float(err)
                best_idx = int(idx)
        if best_idx is None:
            break
        selected.append(best_idx)
        candidates.remove(best_idx)
    return selected


def evaluate_mode_set(
    case: str,
    mode_set: str,
    selection_method: str,
    indices: list[int],
    results: list[dict[str, Any]],
    decomposer: Any,
    domain: DomainSpec,
    *,
    selection_split_name: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case": case,
        "mode_set": mode_set,
        "selection_method": selection_method,
        "selected_mode_indices": mode_indices_json(indices),
        "n_modes": int(len(indices)),
        "selection_split": selection_split_name or "",
        "recommended": False,
    }
    for split in SPLITS:
        split_results = [r for r in results if str(r.get("split")) == split]
        metrics = _mean_metrics_for_results(decomposer, split_results, domain, indices) if split_results else {}
        for col in METRIC_COLS:
            row[f"{split}_{col}"] = metrics.get(col, float("nan"))
    return row


def build_mode_set_rows(
    case: str,
    results: list[dict[str, Any]],
    decomposer: Any,
    domain: DomainSpec,
    *,
    k_list: list[int],
    greedy_k_list: list[int],
    enabled: bool = True,
    max_candidate_modes: int | None = 64,
) -> list[dict[str, Any]]:
    if not enabled:
        return []
    rank = mode_rank(results)
    if rank <= 0:
        return []

    rows: list[dict[str, Any]] = []
    split_for_selection = selection_split(results)
    for k in sorted({int(k) for k in k_list if 0 < int(k) <= rank}):
        indices = list(range(k))
        rows.append(
            evaluate_mode_set(
                case,
                f"prefix_{k}",
                "prefix",
                indices,
                results,
                decomposer,
                domain,
                selection_split_name=split_for_selection,
            )
        )

    if split_for_selection and eligible_for_field_greedy(decomposer):
        greedy_ks = sorted({int(k) for k in greedy_k_list if 0 < int(k) <= rank})
        if greedy_ks:
            order = field_greedy_order(
                decomposer,
                results,
                domain,
                k=max(greedy_ks),
                selection_split_name=split_for_selection,
                max_candidate_modes=max_candidate_modes,
            )
            for k in greedy_ks:
                indices = order[:k]
                if len(indices) != k:
                    continue
                rows.append(
                    evaluate_mode_set(
                        case,
                        f"field_greedy_{k}",
                        "field_greedy",
                        indices,
                        results,
                        decomposer,
                        domain,
                        selection_split_name=split_for_selection,
                    )
                )

    if rows and split_for_selection:
        score_col = f"{split_for_selection}_rel_l2"
        finite = [(i, row.get(score_col, float("nan"))) for i, row in enumerate(rows)]
        finite = [(i, float(v)) for i, v in finite if np.isfinite(v)]
        if finite:
            best_i = min(finite, key=lambda item: (item[1], rows[item[0]]["n_modes"]))[0]
            rows[best_i]["recommended"] = True
    return rows


def load_mode_set_indices(decomp_run: Path, case: str, mode_set: str) -> tuple[list[int], dict[str, Any]]:
    paths = [
        decomp_run / "cases" / case / "outputs" / "mode_set_leaderboard.csv",
        decomp_run / "comparison" / "mode_set_leaderboard.csv",
    ]
    frames = []
    for path in paths:
        if path.exists():
            df = pd.read_csv(path)
            if "case" in df:
                df = df[df["case"].astype(str) == str(case)]
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"mode_set_leaderboard.csv not found for case={case} under {decomp_run}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["case", "mode_set"], keep="first")
    if str(mode_set) == "recommended":
        recommended = df[df["recommended"].astype(str).str.lower().isin({"true", "1", "yes"})]
        if recommended.empty:
            raise ValueError(f"No recommended mode set found for case={case}")
        row = recommended.iloc[0]
    else:
        matched = df[df["mode_set"].astype(str) == str(mode_set)]
        if matched.empty:
            available = ", ".join(df["mode_set"].astype(str).tolist())
            raise ValueError(f"Mode set {mode_set!r} not found for case={case}; available: {available}")
        row = matched.iloc[0]
    data = row.to_dict()
    return parse_mode_indices(data.get("selected_mode_indices")), data
