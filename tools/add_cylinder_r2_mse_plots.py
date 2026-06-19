from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from nsmd.core.artifact import load_joblib, save_df
from nsmd.core.artifact import resolve_run_path
from nsmd.pipeline.helpers import add_back_from_meta
from nsmd.pipeline.run_helpers import load_dataset_and_domain, recover_domain_from_decomposer
from nsmd.plugins.metrics.field import field_metrics
from nsmd.plugins.viz.plots import save_bar_plot, save_line_plot, save_parity_plot, save_scatter_plot, write_html_report


ROOT = Path("runs/cylinder_flow_u_star_full")
DECOMP_RUN = resolve_run_path(ROOT / "decomp_compare" / "latest")
TRAIN_ROOT = ROOT / "train_compare"
OUT_DIR = ROOT / "overall_report" / "r2_mse_plots"
REPRESENTATIVE_SAMPLE_IDS = ["case_0006", "case_0034", "case_0055", "case_0003", "case_0031", "case_0052"]


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in value)


def _sample_re(row: dict[str, Any]) -> float:
    cond = row.get("cond", {}) or {}
    return float(cond.get("Re_case", np.nan))


def _target_split(df: pd.DataFrame) -> pd.DataFrame:
    if "split" in df and (df["split"] == "test").any():
        return df[df["split"] == "test"]
    return df


def _aggregate_leaderboard(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, part in df.groupby(group_cols):
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        target = _target_split(part)
        row = dict(zip(group_cols, keys_tuple))
        for metric in ["rel_l2", "mse", "rmse", "mae", "max_abs", "r2"]:
            if metric in target:
                row[f"test_{metric}_mean"] = float(target[metric].mean())
                row[f"test_{metric}_p95"] = float(target[metric].quantile(0.95))
        rows.append(row)
    out = pd.DataFrame(rows)
    if "test_r2_mean" in out:
        out = out.sort_values("test_r2_mean", ascending=False)
    return out


def _r2_progress_by_k(mode_df: pd.DataFrame) -> pd.DataFrame:
    r2_by_k = mode_df.groupby(["case", "k"], as_index=False)["r2"].mean()
    r2_by_k = r2_by_k.sort_values(["case", "k"])
    r2_by_k["r2_progress_0_1"] = r2_by_k.groupby("case")["r2"].cummax().clip(lower=0.0, upper=1.0)
    return r2_by_k


def _decomp_case_dirs() -> list[Path]:
    cases_root = DECOMP_RUN / "cases"
    return sorted([p for p in cases_root.iterdir() if p.is_dir()])


def build_decomp_sample_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for case_dir in _decomp_case_dirs():
        case = case_dir.name
        results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
        decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
        domain = recover_domain_from_decomposer(decomposer)
        for r in results:
            if r.get("recon_field") is None:
                continue
            metrics = field_metrics(r["true_field"], r["recon_field"], domain)
            rows.append({
                "case": case,
                "sample_id": r["sample_id"],
                "split": r["split"],
                "Re_case": _sample_re(r),
                **metrics,
            })
        del results, decomposer
        gc.collect()
    sample_df = pd.DataFrame(rows)
    leader = _aggregate_leaderboard(sample_df, ["case"])
    save_df(OUT_DIR / "decomp_sample_r2_mse.csv", sample_df)
    save_df(OUT_DIR / "decomp_r2_mse_leaderboard.csv", leader)
    return sample_df, leader


def build_decomp_mode_count_metrics() -> pd.DataFrame:
    existing = pd.read_csv(DECOMP_RUN / "comparison" / "metrics_by_k_all.csv")
    if existing.empty:
        return existing

    cfg = OmegaConf.load(DECOMP_RUN / "configuration" / "resolved.yaml")
    domain, dataset, _manifest = load_dataset_and_domain(cfg, base_dir=Path.cwd())

    rows: list[dict[str, Any]] = []
    for case_dir in _decomp_case_dirs():
        case = case_dir.name
        k_list = sorted(int(k) for k in existing.loc[existing["case"] == case, "k"].dropna().unique())
        if not k_list:
            continue
        preproc = load_joblib(case_dir / "states" / "mode_preprocess" / "state.joblib")
        decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
        ds_pre = preproc.transform(dataset)
        for sample_pre in ds_pre.samples:
            true_raw = add_back_from_meta(sample_pre.field, sample_pre.meta, domain)
            for k, recon_pre in decomposer.rank_sweep(sample_pre, k_list).items():
                recon = add_back_from_meta(recon_pre, sample_pre.meta, domain)
                metrics = field_metrics(true_raw, recon, domain)
                rows.append({
                    "case": case,
                    "sample_id": sample_pre.sample_id,
                    "split": sample_pre.split,
                    "Re_case": float(sample_pre.cond.get("Re_case", np.nan)),
                    "k": int(k),
                    **metrics,
                })
        del preproc, decomposer, ds_pre
        gc.collect()

    mode_df = pd.DataFrame(rows)
    save_df(OUT_DIR / "decomp_metrics_by_k_r2_mse.csv", mode_df)
    return mode_df


def make_decomp_plots(sample_df: pd.DataFrame, leader: pd.DataFrame, mode_df: pd.DataFrame) -> list[str]:
    images: list[str] = []
    if not sample_df.empty:
        save_scatter_plot(OUT_DIR / "decomp_r2_vs_re.png", sample_df, "Re_case", "r2", "case", "Decomposition R2 vs Re")
        save_scatter_plot(OUT_DIR / "decomp_mse_vs_re.png", sample_df, "Re_case", "mse", "case", "Decomposition MSE vs Re")
        images.extend(["decomp_r2_vs_re.png", "decomp_mse_vs_re.png"])
    if not leader.empty:
        save_bar_plot(OUT_DIR / "decomp_leaderboard_r2.png", leader, "case", "test_r2_mean", "Decomposition test R2", ascending=False)
        save_bar_plot(OUT_DIR / "decomp_leaderboard_mse.png", leader, "case", "test_mse_mean", "Decomposition test MSE")
        images.extend(["decomp_leaderboard_r2.png", "decomp_leaderboard_mse.png"])
    if not mode_df.empty:
        r2_by_k = mode_df.groupby(["case", "k"], as_index=False)["r2"].mean()
        mse_by_k = mode_df.groupby(["case", "k"], as_index=False)["mse"].mean()
        save_line_plot(OUT_DIR / "decomp_mode_count_vs_r2_raw_all.png", r2_by_k, "k", "r2", "case", "Mode count vs raw R2")
        r2_progress = _r2_progress_by_k(mode_df)
        save_line_plot(OUT_DIR / "decomp_mode_count_vs_r2_all.png", r2_progress, "k", "r2_progress_0_1", "case", "Mode count vs R2 best-so-far")
        save_line_plot(OUT_DIR / "decomp_mode_count_vs_r2_zoom_0_1.png", r2_progress, "k", "r2_progress_0_1", "case", "Mode count vs R2 best-so-far")
        save_line_plot(OUT_DIR / "decomp_mode_count_vs_mse_all.png", mse_by_k, "k", "mse", "case", "Mode count vs MSE")
        images.extend(["decomp_mode_count_vs_r2_all.png", "decomp_mode_count_vs_r2_raw_all.png", "decomp_mode_count_vs_mse_all.png"])

    top_cases = leader["case"].head(3).tolist() if "case" in leader else []
    for case in top_cases:
        case_dir = DECOMP_RUN / "cases" / case
        results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
        decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
        domain = recover_domain_from_decomposer(decomposer)
        by_id = {r["sample_id"]: r for r in results}
        for sample_id in REPRESENTATIVE_SAMPLE_IDS:
            r = by_id.get(sample_id)
            if not r or r.get("recon_field") is None:
                continue
            name = f"decomp_parity_{_safe_name(case)}_{sample_id}.png"
            save_parity_plot(OUT_DIR / name, r["true_field"], r["recon_field"], domain, f"{case} {sample_id} parity")
            images.append(name)
        del results, decomposer
        gc.collect()
    return images


def _train_run_dirs() -> list[Path]:
    selected_path = ROOT / "overall_report" / "overall_model_leaderboard.csv"
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
        if "train_run" in selected:
            paths = [Path(str(p)) for p in selected["train_run"].dropna().tolist()]
            return [p for p in dict.fromkeys(paths) if p.exists()]
    if not TRAIN_ROOT.exists():
        return []
    return sorted([p for p in TRAIN_ROOT.iterdir() if p.is_dir() and p.name.startswith("train_")])


def build_learning_sample_metrics() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    refs: dict[str, dict[str, Any]] = {}
    upstream_cache: dict[str, tuple[list[dict[str, Any]], Any]] = {}

    for train_dir in _train_run_dirs():
        models_root = train_dir / "models"
        if not models_root.exists():
            continue
        for model_dir in sorted([p for p in models_root.iterdir() if p.is_dir()]):
            meta_path = model_dir / "states" / "model_meta.json"
            pred_path = model_dir / "outputs" / "pred_by_sample.joblib"
            if not meta_path.exists() or not pred_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            upstream_case = str(meta.get("upstream_case", "unknown"))
            if upstream_case not in upstream_cache:
                case_dir = DECOMP_RUN / "cases" / upstream_case
                results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
                decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
                domain = recover_domain_from_decomposer(decomposer)
                upstream_cache[upstream_case] = (results, domain)
            results, domain = upstream_cache[upstream_case]
            by_id = {r["sample_id"]: r for r in results}
            pred_by_sample = load_joblib(pred_path)
            variant = train_dir.name.removeprefix("train_")
            pipeline = f"{variant}/{model_dir.name}"
            refs[pipeline] = {"model_dir": model_dir, "upstream_case": upstream_case, "train_run": train_dir.name}
            for sample_id, pred in pred_by_sample.items():
                r = by_id[sample_id]
                metrics = field_metrics(r["true_field"], pred, domain)
                rows.append({
                    "train_run": train_dir.name,
                    "decomposer": upstream_case,
                    "model": model_dir.name,
                    "pipeline": pipeline,
                    "sample_id": sample_id,
                    "split": r["split"],
                    "Re_case": _sample_re(r),
                    **metrics,
                })
            del pred_by_sample
            gc.collect()

    sample_df = pd.DataFrame(rows)
    leader = _aggregate_leaderboard(sample_df, ["decomposer", "model", "pipeline"])
    save_df(OUT_DIR / "learning_sample_r2_mse.csv", sample_df)
    save_df(OUT_DIR / "learning_r2_mse_leaderboard.csv", leader)
    return sample_df, leader, refs


def make_learning_plots(sample_df: pd.DataFrame, leader: pd.DataFrame, refs: dict[str, dict[str, Any]]) -> list[str]:
    images: list[str] = []
    if not leader.empty:
        save_bar_plot(OUT_DIR / "learning_model_r2.png", leader, "pipeline", "test_r2_mean", "Learning model test R2", ascending=False)
        save_bar_plot(OUT_DIR / "learning_model_mse.png", leader, "pipeline", "test_mse_mean", "Learning model test MSE")
        images.extend(["learning_model_r2.png", "learning_model_mse.png"])

    best_by_decomposer = pd.DataFrame()
    if not leader.empty:
        best_by_decomposer = leader.sort_values("test_r2_mean", ascending=False).groupby("decomposer", as_index=False).head(1)
        best_pipelines = set(best_by_decomposer["pipeline"].tolist())
        best_sample_df = sample_df[sample_df["pipeline"].isin(best_pipelines)]
        save_scatter_plot(OUT_DIR / "learning_best_r2_vs_re.png", best_sample_df, "Re_case", "r2", "pipeline", "Best learning R2 vs Re")
        save_scatter_plot(OUT_DIR / "learning_best_mse_vs_re.png", best_sample_df, "Re_case", "mse", "pipeline", "Best learning MSE vs Re")
        images.extend(["learning_best_r2_vs_re.png", "learning_best_mse_vs_re.png"])

    selected_pipelines = list(best_by_decomposer["pipeline"].tolist()) if not best_by_decomposer.empty else []
    if not leader.empty:
        overall = str(leader.iloc[0]["pipeline"])
        if overall not in selected_pipelines:
            selected_pipelines.insert(0, overall)

    for pipeline in selected_pipelines:
        ref = refs[pipeline]
        model_dir = Path(ref["model_dir"])
        upstream_case = str(ref["upstream_case"])
        case_dir = DECOMP_RUN / "cases" / upstream_case
        results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
        decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
        domain = recover_domain_from_decomposer(decomposer)
        by_id = {r["sample_id"]: r for r in results}
        pred_by_sample = load_joblib(model_dir / "outputs" / "pred_by_sample.joblib")
        for sample_id in REPRESENTATIVE_SAMPLE_IDS:
            if sample_id not in pred_by_sample:
                continue
            r = by_id[sample_id]
            name = f"learning_parity_{_safe_name(pipeline)}_{sample_id}.png"
            save_parity_plot(OUT_DIR / name, r["true_field"], pred_by_sample[sample_id], domain, f"{pipeline} {sample_id} parity")
            images.append(name)
        del results, decomposer, pred_by_sample
        gc.collect()
    return images


def _image_grid(names: list[str]) -> str:
    parts = []
    for name in names:
        parts.append(
            "<figure style='display:inline-block;vertical-align:top;width:48%;min-width:360px;margin:8px'>"
            f"<img src='{name}' style='width:100%;border:1px solid #ddd'>"
            f"<figcaption>{name}</figcaption></figure>"
        )
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decomp_sample, decomp_leader = build_decomp_sample_metrics()
    decomp_mode = build_decomp_mode_count_metrics()
    decomp_images = make_decomp_plots(decomp_sample, decomp_leader, decomp_mode)

    learning_sample, learning_leader, refs = build_learning_sample_metrics()
    learning_images = make_learning_plots(learning_sample, learning_leader, refs)

    sections = [
        ("Decomposition R2/MSE Leaderboard", decomp_leader.to_html(index=False)),
        ("Decomposition Graphs", _image_grid(decomp_images)),
        ("Learning R2/MSE Leaderboard", learning_leader.to_html(index=False)),
        ("Learning Graphs", _image_grid(learning_images)),
    ]
    write_html_report(OUT_DIR / "r2_mse_report.html", "Cylinder Flow u_star R2/MSE Diagnostics", sections)
    print(f"Wrote R2/MSE report to {OUT_DIR / 'r2_mse_report.html'}")


if __name__ == "__main__":
    main()
