from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from nsmd.core.artifact import ensure_dirs, save_config, save_df, save_joblib, save_json, save_run_manifest
from nsmd.core.config import load_group
from nsmd.core.registry import create_decomposer
from nsmd.core.types import RunContext
from nsmd.pipeline.evaluation import apply_threshold_status, diagnostics_from_meta, regime_rows_from_time_metrics, sort_leaderboard, target_split_frame
from nsmd.pipeline.run_helpers import load_dataset_and_domain
from nsmd.pipeline.mode_sets import build_mode_set_rows
from nsmd.plugins.metrics.field import domain_region_metrics, field_metrics, metrics_by_time
from nsmd.plugins.viz.plots import (
    save_animation,
    save_bar_plot,
    save_domain_preview,
    save_line_plot,
    save_parity_plot,
    save_original_recon_error_panel,
    write_html_report,
)
from nsmd.preprocess import ModePreprocessPipeline
from nsmd.pipeline.helpers import add_back_from_meta


def _case_configs(case: Any) -> tuple[Any, Any]:
    case = OmegaConf.to_container(case, resolve=True) if not isinstance(case, dict) else case
    prep_cfg = load_group("mode_preprocess", case["mode_preprocess"])
    decomp_cfg = load_group("decompose", case["decompose"])
    return prep_cfg, decomp_cfg


def _common_k_list(cfg: Any, decomp_cfg: Any) -> list[int]:
    ks = []
    if "rank_sweep" in cfg and cfg.rank_sweep.get("enabled", True):
        ks = list(cfg.rank_sweep.get("k_list", []))
    if hasattr(decomp_cfg, "rank_sweep") and decomp_cfg.rank_sweep.get("enabled", True):
        ks = list(decomp_cfg.rank_sweep.get("k_list", ks))
    return [int(k) for k in ks]


def _representative_results(results: list[dict[str, Any]], cfg: Any) -> list[dict[str, Any]]:
    sample_ids = list(cfg.viz.animation.get("sample_ids", [])) if "sample_ids" in cfg.viz.animation else []
    if sample_ids:
        by_id = {r["sample_id"]: r for r in results}
        selected = [by_id[sid] for sid in sample_ids if sid in by_id]
        if selected:
            return selected
    return [r for r in results if r["split"] in {"test", "val"}] or results


def _r2_progress_by_k(k_df: pd.DataFrame) -> pd.DataFrame:
    plot_df = k_df.groupby(["case", "k"], as_index=False)["r2"].mean()
    plot_df = plot_df.sort_values(["case", "k"])
    plot_df["r2_progress_0_1"] = plot_df.groupby("case")["r2"].cummax().clip(lower=0.0, upper=1.0)
    return plot_df


def _mode_weight_rows(case_name: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    coeffs = [np.asarray(r["coeff"]) for r in results if "coeff" in r]
    if not coeffs:
        return []
    n_modes = min(c.shape[1] for c in coeffs)
    if n_modes <= 0:
        return []
    abs_coeff = np.concatenate([np.abs(c[:, :n_modes]) for c in coeffs], axis=0)
    total = float(np.nansum(abs_coeff**2)) + 1e-12
    rows: list[dict[str, Any]] = []
    for i in range(n_modes):
        values = abs_coeff[:, i]
        rows.append({
            "case": case_name,
            "mode_index": i,
            "mean_abs_coeff": float(np.nanmean(values)),
            "rms_abs_coeff": float(np.sqrt(np.nanmean(values**2))),
            "p95_abs_coeff": float(np.nanquantile(values, 0.95)),
            "max_abs_coeff": float(np.nanmax(values)),
            "energy_fraction": float(np.nansum(values**2) / total),
        })
    return rows


def _mode_set_cfg(cfg: Any) -> tuple[bool, list[int], int | None]:
    mode_sets = cfg.get("mode_sets", {}) if hasattr(cfg, "get") else {}
    enabled = bool(mode_sets.get("enabled", True)) if mode_sets is not None else True
    greedy_k_list = [int(k) for k in mode_sets.get("greedy_k_list", [5, 8])]
    max_candidate_modes = mode_sets.get("max_candidate_modes", 64)
    max_candidate_modes = int(max_candidate_modes) if max_candidate_modes is not None else None
    return enabled, greedy_k_list, max_candidate_modes


def _add_split_summaries(summary: dict[str, Any], metrics_df: pd.DataFrame) -> None:
    metric_cols = ["rel_l2", "mse", "rmse", "mae", "max_abs", "r2", "boundary_rel_l2", "interior_rel_l2"]
    for split in ["train", "val", "test"]:
        part = metrics_df[metrics_df["split"] == split] if "split" in metrics_df else pd.DataFrame()
        if part.empty:
            continue
        for col in metric_cols:
            if col in part:
                summary[f"{split}_{col}_mean"] = float(part[col].mean())
                summary[f"{split}_{col}_p95"] = float(part[col].quantile(0.95))


def run(ctx: RunContext) -> Path:
    cfg = ctx.cfg
    run_dir = ctx.run_dir
    save_config(run_dir, cfg)
    save_run_manifest(run_dir, "decomp_compare", cfg)

    domain, dataset, manifest = load_dataset_and_domain(cfg, base_dir=Path.cwd())
    save_json(ensure_dirs(run_dir, "inputs") / "dataset_manifest.json", manifest)
    save_df(ensure_dirs(run_dir, "outputs") / "data_quality.csv", pd.DataFrame(dataset.meta.get("quality", [])))
    save_domain_preview(ensure_dirs(run_dir, "plots") / "domain_preview.png", domain)

    all_summary_rows: list[dict[str, Any]] = []
    all_k_rows: list[dict[str, Any]] = []
    all_time_rows: list[dict[str, Any]] = []
    all_regime_rows: list[dict[str, Any]] = []
    all_mode_weight_rows: list[dict[str, Any]] = []
    all_mode_set_rows: list[dict[str, Any]] = []
    report_sections: list[tuple[str, str]] = []
    mode_sets_enabled, greedy_k_list, max_candidate_modes = _mode_set_cfg(cfg)

    for case_cfg in cfg.cases:
        case_dict = OmegaConf.to_container(case_cfg, resolve=True)
        case_name = case_dict["name"]
        case_dir = ensure_dirs(run_dir, "cases", case_name)
        try:
            prep_cfg, decomp_cfg = _case_configs(case_dict)
            preproc = ModePreprocessPipeline.from_config(prep_cfg).fit(dataset)
            ds_pre = preproc.transform(dataset)
            decomposer = create_decomposer(decomp_cfg)
            t0 = time.perf_counter()
            decomposer.fit(ds_pre, domain)
            fit_time = time.perf_counter() - t0
        except Exception as e:
            all_summary_rows.append({"case": case_name, "status": "SKIP", "reason": str(e)})
            continue

        results: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        k_rows: list[dict[str, Any]] = []
        time_rows: list[dict[str, Any]] = []
        transform_t0 = time.perf_counter()
        for sample_pre in ds_pre.samples:
            result = decomposer.transform(sample_pre)
            recon_raw = add_back_from_meta(result.recon, sample_pre.meta, domain) if result.recon is not None else None
            true_raw = add_back_from_meta(sample_pre.field, sample_pre.meta, domain)
            m = field_metrics(true_raw, recon_raw, domain) if recon_raw is not None else {}
            m.update(domain_region_metrics(true_raw, recon_raw, domain) if recon_raw is not None else {})
            row = {"case": case_name, "sample_id": sample_pre.sample_id, "split": sample_pre.split, **m}
            metric_rows.append(row)
            err_t = metrics_by_time(true_raw, recon_raw, domain) if recon_raw is not None else np.full(len(sample_pre.time), np.nan)
            for ti, err in zip(sample_pre.time, err_t):
                time_rows.append({"case": case_name, "sample_id": sample_pre.sample_id, "split": sample_pre.split, "t": float(ti), "rel_l2": float(err)})

            k_list = _common_k_list(cfg, decomp_cfg)
            if k_list:
                for k, recon_k_pre in decomposer.rank_sweep(sample_pre, k_list).items():
                    recon_k = add_back_from_meta(recon_k_pre, sample_pre.meta, domain)
                    km = field_metrics(true_raw, recon_k, domain)
                    k_rows.append({"case": case_name, "sample_id": sample_pre.sample_id, "split": sample_pre.split, "k": int(k), **km})
            results.append({
                "sample_id": sample_pre.sample_id,
                "split": sample_pre.split,
                "cond": result.cond,
                "time": result.time,
                "coeff": result.coeff,
                "true_field": true_raw,
                "recon_field": recon_raw,
                "sample_meta": sample_pre.meta,
            })
        transform_time = time.perf_counter() - transform_t0

        metrics_df = apply_threshold_status(pd.DataFrame(metric_rows), cfg.eval)
        k_df = pd.DataFrame(k_rows)
        time_df = pd.DataFrame(time_rows)
        regime_df = pd.DataFrame(regime_rows_from_time_metrics(time_df, cfg.eval, entity_col="case"))
        save_df(case_dir / "outputs" / "metrics_by_sample.csv", metrics_df)
        save_df(case_dir / "outputs" / "metrics_by_k.csv", k_df)
        save_df(case_dir / "outputs" / "metrics_by_time.csv", time_df)
        save_df(case_dir / "outputs" / "metrics_by_regime.csv", regime_df)
        mode_weight_rows = _mode_weight_rows(case_name, results)
        save_df(case_dir / "outputs" / "mode_weights.csv", pd.DataFrame(mode_weight_rows))
        mode_set_rows = build_mode_set_rows(
            case_name,
            results,
            decomposer,
            domain,
            k_list=_common_k_list(cfg, decomp_cfg),
            greedy_k_list=greedy_k_list,
            enabled=mode_sets_enabled,
            max_candidate_modes=max_candidate_modes,
        )
        mode_set_df = pd.DataFrame(mode_set_rows)
        save_df(case_dir / "outputs" / "mode_set_leaderboard.csv", mode_set_df)
        save_joblib(case_dir / "outputs" / "decomp_results.joblib", results)
        save_joblib(case_dir / "states" / "mode_preprocess" / "state.joblib", preproc)
        save_joblib(case_dir / "states" / "decomposer" / "state.joblib", decomposer)
        coeff_meta = decomposer.coeff_meta()
        mode_meta = decomposer.mode_meta()
        diagnostics = diagnostics_from_meta(coeff_meta, mode_meta)
        save_json(case_dir / "states" / "decomposer" / "coeff_meta.json", coeff_meta)
        save_json(case_dir / "states" / "decomposer" / "mode_meta.json", mode_meta)
        save_json(case_dir / "states" / "decomposer" / "diagnostics_meta.json", diagnostics)
        save_json(case_dir / "states" / "domain_meta.json", {"name": domain.name, "shape": domain.shape, "n_valid": domain.n_valid})

        # Case summary by test if available, otherwise all samples.
        target = target_split_frame(metrics_df)
        summary = {
            "case": case_name,
            "status": "OK",
            "n_samples": int(len(metrics_df)),
            "fit_time_sec": float(fit_time),
            "transform_time_sec": float(transform_time),
            "rank": diagnostics.get("rank"),
            "is_complex": diagnostics.get("is_complex", False),
            "method_note": diagnostics.get("method_note", ""),
            "inverse_note": diagnostics.get("inverse_note", ""),
        }
        for col in ["rel_l2", "mse", "rmse", "mae", "max_abs", "r2", "boundary_rel_l2", "interior_rel_l2"]:
            if col in target:
                summary[f"test_{col}_mean"] = float(target[col].mean())
                summary[f"test_{col}_p95"] = float(target[col].quantile(0.95))
        _add_split_summaries(summary, metrics_df)
        all_summary_rows.append(summary)
        all_k_rows.extend(k_rows)
        all_time_rows.extend(time_rows)
        all_regime_rows.extend(regime_df.to_dict("records"))
        all_mode_weight_rows.extend(mode_weight_rows)
        all_mode_set_rows.extend(mode_set_rows)

        # Plots per case.
        if not k_df.empty:
            save_line_plot(case_dir / "plots" / "mode_count_vs_error.png", k_df.groupby(["case", "k"], as_index=False)["rel_l2"].mean(), "k", "rel_l2", "case", "Mode count vs error")
            if "r2" in k_df:
                save_line_plot(case_dir / "plots" / "mode_count_vs_r2_raw.png", k_df.groupby(["case", "k"], as_index=False)["r2"].mean(), "k", "r2", "case", "Mode count vs raw R2")
                save_line_plot(case_dir / "plots" / "mode_count_vs_r2.png", _r2_progress_by_k(k_df), "k", "r2_progress_0_1", "case", "Mode count vs R2 best-so-far")
            if "mse" in k_df:
                save_line_plot(case_dir / "plots" / "mode_count_vs_mse.png", k_df.groupby(["case", "k"], as_index=False)["mse"].mean(), "k", "mse", "case", "Mode count vs MSE")
        # Representative panels/animations.
        reps = _representative_results(results, cfg)
        for r in reps[: int(cfg.viz.animation.get("max_cases_per_split", 2))]:
            mid = len(r["time"]) // 2
            if r["recon_field"] is None:
                continue
            save_original_recon_error_panel(case_dir / "plots" / f"{r['sample_id']}_panel.png", r["true_field"][mid], r["recon_field"][mid], domain, float(r["time"][mid]), title=f"{case_name} {r['sample_id']}")
            save_parity_plot(case_dir / "plots" / f"{r['sample_id']}_parity.png", r["true_field"], r["recon_field"], domain, title=f"{case_name} {r['sample_id']} parity")
            if bool(cfg.viz.get("make_animation", True)):
                save_animation(case_dir / "plots" / f"{r['sample_id']}_animation.gif", r["true_field"], r["recon_field"], domain, r["time"], title=f"{case_name} {r['sample_id']}", fps=int(cfg.viz.animation.get("fps", 8)))

        diag_html = pd.DataFrame([diagnostics]).to_html(index=False)
        regime_html = regime_df.to_html(index=False) if not regime_df.empty else "<p>No regime metrics.</p>"
        mode_set_html = mode_set_df.to_html(index=False) if not mode_set_df.empty else "<p>No mode-set metrics.</p>"
        report_sections.append((case_name, metrics_df.describe(include="all").to_html() + "<h3>Diagnostics</h3>" + diag_html + "<h3>Mode sets</h3>" + mode_set_html + "<h3>Regimes</h3>" + regime_html))

    leaderboard = pd.DataFrame(all_summary_rows)
    primary_metric = str(cfg.get("selection", {}).get("primary_metric", "test_rel_l2_mean")) if hasattr(cfg, "get") else "test_rel_l2_mean"
    leaderboard = sort_leaderboard(leaderboard, primary_metric, "case")
    save_df(ensure_dirs(run_dir, "comparison") / "leaderboard.csv", leaderboard)
    all_k_df = pd.DataFrame(all_k_rows)
    all_time_df = pd.DataFrame(all_time_rows)
    all_regime_df = pd.DataFrame(all_regime_rows)
    all_mode_weight_df = pd.DataFrame(all_mode_weight_rows)
    all_mode_set_df = pd.DataFrame(all_mode_set_rows)
    save_df(run_dir / "comparison" / "metrics_by_k_all.csv", all_k_df)
    save_df(run_dir / "comparison" / "metrics_by_time_all.csv", all_time_df)
    save_df(run_dir / "comparison" / "metrics_by_regime_all.csv", all_regime_df)
    save_df(run_dir / "comparison" / "mode_weights_all.csv", all_mode_weight_df)
    save_df(run_dir / "comparison" / "mode_set_leaderboard.csv", all_mode_set_df)
    recommended_mode_sets = all_mode_set_df[all_mode_set_df["recommended"] == True].copy() if "recommended" in all_mode_set_df else pd.DataFrame()
    save_df(run_dir / "comparison" / "recommended_mode_sets.csv", recommended_mode_sets)
    if not all_k_df.empty:
        plot_df = all_k_df.groupby(["case", "k"], as_index=False)["rel_l2"].mean()
        save_line_plot(run_dir / "comparison" / "mode_count_vs_error_all.png", plot_df, "k", "rel_l2", "case", "Mode count vs error")
        if "r2" in all_k_df:
            raw_df = all_k_df.groupby(["case", "k"], as_index=False)["r2"].mean()
            save_line_plot(run_dir / "comparison" / "mode_count_vs_r2_raw_all.png", raw_df, "k", "r2", "case", "Mode count vs raw R2")
            save_line_plot(run_dir / "comparison" / "mode_count_vs_r2_all.png", _r2_progress_by_k(all_k_df), "k", "r2_progress_0_1", "case", "Mode count vs R2 best-so-far")
        if "mse" in all_k_df:
            plot_df = all_k_df.groupby(["case", "k"], as_index=False)["mse"].mean()
            save_line_plot(run_dir / "comparison" / "mode_count_vs_mse_all.png", plot_df, "k", "mse", "case", "Mode count vs MSE")
    if not leaderboard.empty and primary_metric in leaderboard:
        save_bar_plot(run_dir / "comparison" / "leaderboard_rel_l2.png", leaderboard[leaderboard["status"] == "OK"], "case", primary_metric, "Decomposition leaderboard")
    ok_leaderboard = leaderboard[leaderboard["status"] == "OK"] if "status" in leaderboard else leaderboard
    if not ok_leaderboard.empty and "test_r2_mean" in ok_leaderboard:
        save_bar_plot(run_dir / "comparison" / "leaderboard_r2.png", ok_leaderboard, "case", "test_r2_mean", "Decomposition R2 leaderboard", ascending=False)
    if not ok_leaderboard.empty and "test_mse_mean" in ok_leaderboard:
        save_bar_plot(run_dir / "comparison" / "leaderboard_mse.png", ok_leaderboard, "case", "test_mse_mean", "Decomposition MSE leaderboard")
    quality_html = pd.DataFrame(dataset.meta.get("quality", [])).to_html(index=False)
    recommended_html = recommended_mode_sets.to_html(index=False) if not recommended_mode_sets.empty else "<p>No recommended mode sets.</p>"
    write_html_report(run_dir / "decomp_report.html", "Decomposition comparison", [("Leaderboard", leaderboard.to_html(index=False)), ("Recommended mode sets", recommended_html), ("Data quality", quality_html), *report_sections[:12]])
    return run_dir
