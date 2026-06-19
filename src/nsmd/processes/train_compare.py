from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from nsmd.core.artifact import ensure_dirs, load_joblib, save_config, save_df, save_joblib, save_json, save_run_manifest
from nsmd.core.config import load_group
from nsmd.core.registry import create_model, create_train_preprocess, import_builtin_plugins
from nsmd.core.types import RunContext
from nsmd.pipeline.evaluation import apply_threshold_status, regime_rows_from_time_metrics, select_best, sort_leaderboard, target_split_frame
from nsmd.pipeline.mode_sets import load_mode_set_indices
from nsmd.pipeline.run_helpers import recover_domain_from_decomposer, resolve_upstream_run
from nsmd.plugins.metrics.coeff import coeff_metrics
from nsmd.plugins.metrics.field import domain_region_metrics, field_metrics, metrics_by_time
from nsmd.plugins.viz.plots import (
    save_animation,
    save_bar_plot,
    save_line_plot,
    save_parity_plot,
    save_scatter_plot,
    save_original_recon_error_panel,
    write_html_report,
)
from nsmd.pipeline.helpers import coeff_rows_from_results


def _load_upstream(cfg: Any):
    decomp_run = resolve_upstream_run(cfg.upstream.decomp_run)
    case = str(cfg.upstream.case)
    case_dir = decomp_run / "cases" / case
    if not case_dir.exists():
        raise FileNotFoundError(f"Upstream decomposition case not found: {case_dir}")
    results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
    decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
    domain = recover_domain_from_decomposer(decomposer)
    return decomp_run, case, case_dir, results, decomposer, domain


def _make_design(preproc: Any, results: list[dict[str, Any]], condition_cols: list[str]):
    cond_rows, coeff_rows, sample_ids, times, splits = coeff_rows_from_results(results, condition_cols)
    X = preproc.build_X(cond_rows, times, condition_cols)
    return X, coeff_rows, np.asarray(sample_ids), times, splits


def _apply_upstream_mode_set(cfg: Any, train_preproc: Any, decomp_run: Path, upstream_case: str) -> dict[str, Any]:
    requested = ""
    if "upstream" in cfg and "mode_set" in cfg.upstream:
        requested = str(cfg.upstream.mode_set)
    explicit = getattr(train_preproc, "mode_indices", None)
    if not requested:
        return {"requested_mode_set": "", "applied": False, "reason": "not requested"}
    if explicit is not None:
        return {"requested_mode_set": requested, "applied": False, "reason": "explicit train_preprocess.mode_indices takes precedence", "mode_indices": list(explicit)}
    indices, row = load_mode_set_indices(decomp_run, upstream_case, requested)
    train_preproc.mode_indices = indices
    train_preproc.k = len(indices)
    train_preproc.mode_selection = f"mode_set:{row.get('mode_set', requested)}"
    return {
        "requested_mode_set": requested,
        "applied": True,
        "mode_set": row.get("mode_set", requested),
        "selection_method": row.get("selection_method", ""),
        "selection_split": row.get("selection_split", ""),
        "mode_indices": indices,
    }


def _representative_results(results: list[dict[str, Any]], cfg: Any) -> list[dict[str, Any]]:
    sample_ids = list(cfg.viz.animation.get("sample_ids", [])) if "sample_ids" in cfg.viz.animation else []
    if sample_ids:
        by_id = {r["sample_id"]: r for r in results}
        selected = [by_id[sid] for sid in sample_ids if sid in by_id]
        if selected:
            return selected
    return [r for r in results if r["split"] in {"test", "val"}] or results


def _add_field_split_summaries(summary: dict[str, Any], field_df: pd.DataFrame) -> None:
    metric_cols = ["rel_l2", "mse", "rmse", "mae", "max_abs", "r2", "boundary_rel_l2", "interior_rel_l2"]
    for split in ["train", "val", "test"]:
        part = field_df[field_df["split"] == split] if "split" in field_df else pd.DataFrame()
        if part.empty:
            continue
        for col in metric_cols:
            if col in part:
                summary[f"{split}_field_{col}_mean"] = float(part[col].mean())
                summary[f"{split}_field_{col}_p95"] = float(part[col].quantile(0.95))


def _add_coeff_split_summaries(summary: dict[str, Any], coeff_eval_df: pd.DataFrame) -> None:
    for split in ["train", "val", "test"]:
        part = coeff_eval_df[coeff_eval_df["split"] == split] if "split" in coeff_eval_df else pd.DataFrame()
        if part.empty:
            continue
        for col in ["coeff_rmse", "coeff_mae", "coeff_r2"]:
            if col in part:
                summary[f"{split}_{col}"] = float(part[col].mean())


def run(ctx: RunContext) -> Path:
    cfg = ctx.cfg
    run_dir = ctx.run_dir
    save_config(run_dir, cfg)
    save_run_manifest(run_dir, "train_compare", cfg)
    import_builtin_plugins()

    print("[nsmd] loading upstream decomposition")
    decomp_run, upstream_case, case_dir, results, decomposer, domain = _load_upstream(cfg)
    condition_cols = list(results[0]["cond"].keys()) if results else []

    print("[nsmd] building coefficient dataset")
    train_preproc = create_train_preprocess(cfg.train_preprocess)
    mode_set_info = _apply_upstream_mode_set(cfg, train_preproc, decomp_run, upstream_case)
    save_json(
        ensure_dirs(run_dir, "inputs") / "upstream_manifest.json",
        {"decomp_run": str(decomp_run), "case": upstream_case, "condition_cols": condition_cols, "mode_set": mode_set_info},
    )
    X_raw, coeff_rows, sample_ids, times, splits = _make_design(train_preproc, results, condition_cols)
    train_mask = splits == "train"
    if not train_mask.any():
        train_mask = np.ones_like(splits, dtype=bool)
    X_train, Y_train = train_preproc.fit_transform(X_raw[train_mask], coeff_rows[train_mask])
    X_all = train_preproc.transform_X(X_raw)

    model_summary_rows: list[dict[str, Any]] = []
    all_time_rows: list[dict[str, Any]] = []
    all_regime_rows: list[dict[str, Any]] = []
    report_sections: list[tuple[str, str]] = []

    for model_case in cfg.models:
        model_case_d = OmegaConf.to_container(model_case, resolve=True)
        model_name = model_case_d["name"]
        model_cfg = load_group("model", model_case_d["model"])
        model_dir = ensure_dirs(run_dir, "models", model_name)
        try:
            print(f"[nsmd] training model: {model_name}")
            model = create_model(model_cfg)
            t0 = time.perf_counter()
            model.fit(X_train, Y_train)
            fit_time = time.perf_counter() - t0
            pred_t0 = time.perf_counter()
            Y_pred_all_scaled = model.predict(X_all)
            predict_time = time.perf_counter() - pred_t0
            coeff_pred_all = train_preproc.inverse_transform_Y(Y_pred_all_scaled)
            print(f"[nsmd] evaluating model: {model_name}")
        except Exception as e:
            model_summary_rows.append({"model": model_name, "status": "SKIP", "reason": str(e)})
            continue

        # Row-level coeff metrics by split.
        coeff_eval_rows = []
        for sp in sorted(set(splits)):
            m = splits == sp
            coeff_eval_rows.append({"model": model_name, "split": sp, **coeff_metrics(train_preproc.select_coeff_columns(coeff_rows[m]), train_preproc.select_coeff_columns(coeff_pred_all[m]))})
        coeff_eval_df = pd.DataFrame(coeff_eval_rows)
        save_df(model_dir / "outputs" / "coeff_metrics.csv", coeff_eval_df)

        # Reconstruct per sample and evaluate field-space metrics.
        field_rows = []
        time_rows = []
        pred_by_sample: dict[str, np.ndarray] = {}
        offset = 0
        for r in results:
            T = len(r["time"])
            coeff_pred = coeff_pred_all[offset : offset + T]
            offset += T
            recon_pre = decomposer.inverse_transform(coeff_pred, sample_meta=r.get("sample_meta", {}))
            add_back = r.get("sample_meta", {}).get("preprocess", {}).get("add_back")
            recon = recon_pre + np.asarray(add_back)[None, :, :] if add_back is not None else recon_pre
            recon[:, ~domain.mask] = np.nan
            true = r["true_field"]
            pred_by_sample[r["sample_id"]] = recon
            fm = field_metrics(true, recon, domain)
            fm.update(domain_region_metrics(true, recon, domain))
            field_rows.append({"model": model_name, "sample_id": r["sample_id"], "split": r["split"], **fm})
            err_t = metrics_by_time(true, recon, domain)
            for ti, err in zip(r["time"], err_t):
                time_rows.append({"model": model_name, "sample_id": r["sample_id"], "split": r["split"], "t": float(ti), "rel_l2": float(err)})

        field_df = apply_threshold_status(pd.DataFrame(field_rows), cfg.eval)
        time_df = pd.DataFrame(time_rows)
        regime_df = pd.DataFrame(regime_rows_from_time_metrics(time_df, cfg.eval, entity_col="model"))
        save_df(model_dir / "outputs" / "field_metrics.csv", field_df)
        save_df(model_dir / "outputs" / "field_metrics_by_time.csv", time_df)
        save_df(model_dir / "outputs" / "field_metrics_by_regime.csv", regime_df)
        save_joblib(model_dir / "states" / "model.joblib", model)
        save_joblib(model_dir / "states" / "train_preprocess.joblib", train_preproc)
        save_json(model_dir / "states" / "model_meta.json", {"model": model.meta(), "train_preprocess": train_preproc.meta(), "upstream_decomp_run": str(decomp_run), "upstream_case": upstream_case, "mode_set": mode_set_info})
        save_joblib(model_dir / "outputs" / "pred_by_sample.joblib", pred_by_sample)

        target = target_split_frame(field_df)
        summary = {"model": model_name, "status": "OK", "fit_time_sec": float(fit_time), "predict_time_sec": float(predict_time)}
        for col in ["rel_l2", "mse", "rmse", "mae", "max_abs", "r2", "boundary_rel_l2", "interior_rel_l2"]:
            summary[f"test_field_{col}_mean"] = float(target[col].mean())
            summary[f"test_field_{col}_p95"] = float(target[col].quantile(0.95))
        _add_field_split_summaries(summary, field_df)
        # Add coeff test metrics.
        coeff_target = coeff_eval_df[coeff_eval_df["split"] == "test"] if "test" in set(coeff_eval_df["split"]) else coeff_eval_df
        for col in ["coeff_rmse", "coeff_mae", "coeff_r2"]:
            if col in coeff_target:
                summary[f"test_{col}"] = float(coeff_target[col].mean())
        _add_coeff_split_summaries(summary, coeff_eval_df)
        model_summary_rows.append(summary)
        all_time_rows.extend(time_rows)
        all_regime_rows.extend(regime_df.to_dict("records"))

        # Representative plots.
        reps = _representative_results(results, cfg)
        for r in reps[: int(cfg.viz.animation.get("max_cases_per_split", 2))]:
            pred = pred_by_sample[r["sample_id"]]
            mid = len(r["time"]) // 2
            save_original_recon_error_panel(model_dir / "plots" / f"{r['sample_id']}_panel.png", r["true_field"][mid], pred[mid], domain, float(r["time"][mid]), title=f"{model_name} {r['sample_id']}")
            save_parity_plot(model_dir / "plots" / f"{r['sample_id']}_parity.png", r["true_field"], pred, domain, title=f"{model_name} {r['sample_id']} parity")
            if bool(cfg.viz.get("make_animation", True)):
                save_animation(model_dir / "plots" / f"{r['sample_id']}_animation.gif", r["true_field"], pred, domain, r["time"], title=f"{model_name} {r['sample_id']}", fps=int(cfg.viz.animation.get("fps", 8)))
        if "r2" in field_df:
            save_scatter_plot(model_dir / "plots" / "field_r2_by_sample.png", field_df, "sample_id", "r2", "split", f"{model_name} field R2 by sample")
        if "mse" in field_df:
            save_scatter_plot(model_dir / "plots" / "field_mse_by_sample.png", field_df, "sample_id", "mse", "split", f"{model_name} field MSE by sample")
        meta_html = pd.DataFrame([{"model": model.meta(), "train_preprocess": train_preproc.meta(), "mode_set": mode_set_info}]).to_html(index=False)
        regime_html = regime_df.to_html(index=False) if not regime_df.empty else "<p>No regime metrics.</p>"
        report_sections.append((model_name, field_df.describe(include="all").to_html() + "<h3>Model metadata</h3>" + meta_html + "<h3>Regimes</h3>" + regime_html))

    leaderboard = pd.DataFrame(model_summary_rows)
    primary_metric = str(cfg.selection.get("primary_metric", "test_field_rel_l2_mean")) if "selection" in cfg else "test_field_rel_l2_mean"
    leaderboard = sort_leaderboard(leaderboard, primary_metric, "model")
    comp_dir = ensure_dirs(run_dir, "comparison")
    save_df(comp_dir / "model_leaderboard.csv", leaderboard)
    save_df(comp_dir / "field_metrics_by_time_all.csv", pd.DataFrame(all_time_rows))
    save_df(comp_dir / "field_metrics_by_regime_all.csv", pd.DataFrame(all_regime_rows))
    best = select_best(leaderboard, primary_metric, "model")
    if best is not None:
        (comp_dir / "best_model.txt").write_text(best, encoding="utf-8")
    if not leaderboard.empty and primary_metric in leaderboard:
        save_bar_plot(comp_dir / "model_leaderboard_rel_l2.png", leaderboard[leaderboard["status"] == "OK"], "model", primary_metric, "Learning model leaderboard")
    ok_leaderboard = leaderboard[leaderboard["status"] == "OK"] if "status" in leaderboard else leaderboard
    if not ok_leaderboard.empty and "test_field_r2_mean" in ok_leaderboard:
        save_bar_plot(comp_dir / "model_leaderboard_r2.png", ok_leaderboard, "model", "test_field_r2_mean", "Learning model R2 leaderboard", ascending=False)
    if not ok_leaderboard.empty and "test_field_mse_mean" in ok_leaderboard:
        save_bar_plot(comp_dir / "model_leaderboard_mse.png", ok_leaderboard, "model", "test_field_mse_mean", "Learning model MSE leaderboard")
    write_html_report(run_dir / "train_report.html", "Learning model comparison", [("Leaderboard", leaderboard.to_html(index=False)), ("Upstream", pd.DataFrame([{"decomp_run": str(decomp_run), "case": upstream_case, "condition_cols": condition_cols, "mode_set": mode_set_info}]).to_html(index=False)), *report_sections[:12]])
    return run_dir
