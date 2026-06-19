from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from nsmd.core.artifact import resolve_run_path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "prepared_datasets" / "cylinder_flow_Re100_142_v1_56cases_u_star_64x16_t194"
SPLIT_CSV = DATASET_DIR / "conditions_re_interleaved.csv"
OUTPUT_ROOT = ROOT / "runs" / "cylinder_flow_u_star_full"
REPORT_DIR = OUTPUT_ROOT / "overall_report"
REPRESENTATIVE_SAMPLE_IDS = ["case_0006", "case_0034", "case_0055", "case_0003", "case_0031", "case_0052"]
STABLE_DECOMP_CANDIDATES = ["pod_svd_rank64", "weighted_pod_rank64", "dmd_exact_rank48"]


def run_command(args: list[str]) -> None:
    print("[cylinder-pipeline]", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def workflow_latest(workflow: str) -> Path:
    return resolve_run_path(OUTPUT_ROOT / workflow / "latest")


def ensure_split_csv() -> Path:
    cond = pd.read_csv(DATASET_DIR / "conditions.csv")
    cond = cond.sort_values("Re_case").reset_index(drop=True)
    cond["split"] = "train"
    cond.loc[cond.index % 7 == 3, "split"] = "val"
    cond.loc[cond.index % 7 == 6, "split"] = "test"
    cond.to_csv(SPLIT_CSV, index=False)
    split_summary = cond.groupby("split")["Re_case"].agg(["count", "min", "max"]).reset_index()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    split_summary.to_csv(REPORT_DIR / "split_summary.csv", index=False)
    return SPLIT_CSV


def run_nsmd_workflows(skip_existing: bool) -> tuple[Path, list[dict[str, Any]], Path]:
    ensure_split_csv()
    validate_dir = OUTPUT_ROOT / "validate_dataset" / "validate_cylinder"
    decomp_dir = OUTPUT_ROOT / "decomp_compare" / "decomp_compare"

    if not skip_existing or not (validate_dir / "validate_report.html").exists():
        run_command(
            [
                sys.executable,
                "-m",
                "nsmd.run",
                "preset=validate",
                "dataset=cylinder_flow_re100_142_u_star_64x16_re_interleaved",
                "domain=cylinder_flow_re100_142_64x16",
                f"project.output_root={OUTPUT_ROOT}",
                "project.run_name=validate_cylinder",
            ]
        )
        validate_dir = workflow_latest("validate_dataset")

    if not skip_existing or not (decomp_dir / "comparison" / "leaderboard.csv").exists():
        run_command([sys.executable, "-m", "nsmd.run", "preset=cylinder_decomp_full", f"project.output_root={OUTPUT_ROOT}", "project.run_name=decomp_compare"])
        decomp_dir = workflow_latest("decomp_compare")
    elif (OUTPUT_ROOT / "decomp_compare" / "latest").exists() or (OUTPUT_ROOT / "decomp_compare" / "latest.txt").exists():
        decomp_dir = workflow_latest("decomp_compare")

    selected = select_training_decomposers(decomp_dir)
    train_runs: list[dict[str, Any]] = []
    for row in selected:
        suffix = f"_{row['mode_set']}" if row.get("mode_set") else ""
        run_name = f"train_{row['case']}_k{row['selected_k']}{suffix}"
        train_dir = OUTPUT_ROOT / "train_compare" / run_name
        if not skip_existing or not (train_dir / "comparison" / "model_leaderboard.csv").exists():
            mode_set_arg = [f"upstream.mode_set={row['mode_set']}"] if row.get("mode_set") else []
            run_command(
                [
                    sys.executable,
                    "-m",
                    "nsmd.run",
                    "preset=cylinder_train_full",
                    f"upstream.decomp_run={decomp_dir}",
                    f"upstream.case={row['case']}",
                    *mode_set_arg,
                    f"train_preprocess.k={row['selected_k']}",
                    f"project.output_root={OUTPUT_ROOT}",
                    f"project.run_name={run_name}",
                    "viz.make_animation=false",
                ]
            )
            train_dir = workflow_latest("train_compare")
        row = dict(row)
        row["train_run"] = str(train_dir)
        train_runs.append(row)

    overall = summarize_training_runs(train_runs)
    best = overall.iloc[0].to_dict()
    infer_dir = OUTPUT_ROOT / "infer_single" / f"infer_{best['decomposer']}_{best['model']}"
    if not skip_existing or not (infer_dir / "outputs" / "pred_field.csv").exists():
        run_command(
            [
                sys.executable,
                "-m",
                "nsmd.run",
                "preset=infer_single",
                f"upstream.train_run={best['train_run']}",
                "upstream.model_case=best",
                f"query.condition_csv={DATASET_DIR / 'query_condition.csv'}",
                "time.start=0.0",
                "time.stop=7.0",
                "time.num=194",
                "outputs.make_animation=true",
                f"project.output_root={OUTPUT_ROOT}",
                f"project.run_name={infer_dir.name}",
            ]
        )
        infer_dir = workflow_latest("infer_single")
    return decomp_dir, train_runs, infer_dir


def select_training_decomposers(decomp_dir: Path) -> list[dict[str, Any]]:
    leaderboard = pd.read_csv(decomp_dir / "comparison" / "leaderboard.csv")
    metrics_k = pd.read_csv(decomp_dir / "comparison" / "metrics_by_k_all.csv")
    ok = leaderboard[(leaderboard["status"] == "OK") & leaderboard["case"].isin(STABLE_DECOMP_CANDIDATES)].copy()
    decomp_metric = "val_rel_l2_mean" if "val_rel_l2_mean" in ok else "test_rel_l2_mean"
    ok = ok.sort_values(decomp_metric, kind="stable").head(3)
    mode_sets = _load_mode_sets(decomp_dir)
    selected: list[dict[str, Any]] = []
    for _, row in ok.iterrows():
        case = str(row["case"])
        for variant in _select_mode_set_variants(mode_sets, metrics_k, case):
            selected.append(
                {
                    "case": case,
                    "selected_k": int(variant["selected_k"]),
                    "mode_set": variant["mode_set"],
                    "selection_method": variant["selection_method"],
                    "selection_note": variant["selection_note"],
                    "knee_val_rel_l2": float(variant.get("val_rel_l2", np.nan)) if np.isfinite(variant.get("val_rel_l2", np.nan)) else np.nan,
                    "knee_test_rel_l2": float(variant.get("test_rel_l2", np.nan)) if np.isfinite(variant.get("test_rel_l2", np.nan)) else np.nan,
                    "decomp_test_rel_l2_mean": float(row["test_rel_l2_mean"]),
                    "decomp_test_rel_l2_p95": float(row["test_rel_l2_p95"]),
                }
            )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected).to_csv(REPORT_DIR / "selected_decomposers.csv", index=False)
    return selected


def _load_mode_sets(decomp_dir: Path) -> pd.DataFrame:
    path = decomp_dir / "comparison" / "mode_set_leaderboard.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _select_mode_set_variants(mode_sets: pd.DataFrame, metrics_k: pd.DataFrame, case: str) -> list[dict[str, Any]]:
    if mode_sets.empty:
        selected_k, val_rel_l2, note = _select_prefix_k(metrics_k, case)
        return [{"mode_set": "", "selected_k": selected_k, "selection_method": "prefix", "selection_note": note, "val_rel_l2": val_rel_l2}]

    part = mode_sets[mode_sets["case"].astype(str) == case].copy()
    variants: list[dict[str, Any]] = []
    prefix = part[part["selection_method"].astype(str) == "prefix"].copy()
    if not prefix.empty:
        score_col = "val_rel_l2" if "val_rel_l2" in prefix and prefix["val_rel_l2"].notna().any() else "train_rel_l2"
        best_err = float(prefix[score_col].min())
        best_prefix = prefix[prefix[score_col] <= best_err * 1.02].sort_values(["n_modes", score_col], kind="stable").iloc[0]
        variants.append(_variant_from_mode_set_row(best_prefix, f"prefix knee within 2% of best {score_col}"))

    if "dmd" in case:
        recommended = part[part["recommended"].astype(str).str.lower().isin({"true", "1", "yes"})]
        for _, row in recommended.iterrows():
            variant = _variant_from_mode_set_row(row, "recommended by validation field-space reconstruction")
            if variant["mode_set"] not in {v["mode_set"] for v in variants}:
                variants.append(variant)
        for name in ["field_greedy_5", "field_greedy_8"]:
            matched = part[part["mode_set"].astype(str) == name]
            if not matched.empty and name not in {v["mode_set"] for v in variants}:
                variants.append(_variant_from_mode_set_row(matched.iloc[0], "DMD field-space greedy candidate"))

    return variants


def _variant_from_mode_set_row(row: pd.Series, note: str) -> dict[str, Any]:
    return {
        "mode_set": str(row["mode_set"]),
        "selected_k": int(row["n_modes"]),
        "selection_method": str(row["selection_method"]),
        "selection_note": note,
        "val_rel_l2": float(row.get("val_rel_l2", np.nan)),
        "test_rel_l2": float(row.get("test_rel_l2", np.nan)),
    }


def _select_prefix_k(metrics_k: pd.DataFrame, case: str) -> tuple[int, float, str]:
    split = "val" if "val" in set(metrics_k.get("split", pd.Series(dtype=str)).astype(str)) else "train"
    part = metrics_k[(metrics_k["case"] == case) & (metrics_k["split"] == split) & (metrics_k["k"] <= 32)]
    by_k = part.groupby("k", as_index=False)["rel_l2"].mean().sort_values("k")
    best_err = float(by_k["rel_l2"].min())
    knee = by_k[by_k["rel_l2"] <= best_err * 1.02].iloc[0]
    return int(knee["k"]), float(knee["rel_l2"]), f"prefix knee within 2% of best {split} rel_l2 up to k<=32"


def summarize_training_runs(train_runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run in train_runs:
        train_dir = Path(run["train_run"])
        leaderboard = pd.read_csv(train_dir / "comparison" / "model_leaderboard.csv")
        best = leaderboard[leaderboard["status"] == "OK"].iloc[0].to_dict()
        rows.append(
            {
                "decomposer": run["case"],
                "selected_k": run["selected_k"],
                "mode_set": run.get("mode_set", ""),
                "selection_method": run.get("selection_method", "prefix"),
                "model": best["model"],
                "val_field_rel_l2_mean": best.get("val_field_rel_l2_mean", np.nan),
                "val_field_rel_l2_p95": best.get("val_field_rel_l2_p95", np.nan),
                "test_field_rel_l2_mean": best["test_field_rel_l2_mean"],
                "test_field_rel_l2_p95": best["test_field_rel_l2_p95"],
                "test_coeff_r2": best.get("test_coeff_r2", np.nan),
                "train_run": str(train_dir),
            }
        )
    sort_col = "val_field_rel_l2_mean" if any(np.isfinite(r.get("val_field_rel_l2_mean", np.nan)) for r in rows) else "test_field_rel_l2_mean"
    out = pd.DataFrame(rows).sort_values(sort_col, kind="stable").reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORT_DIR / "overall_model_leaderboard.csv", index=False)
    return out


def generate_best_learning_animations(train_runs: list[dict[str, Any]]) -> list[Path]:
    from nsmd.core.artifact import load_joblib
    from nsmd.pipeline.run_helpers import recover_domain_from_decomposer
    from nsmd.plugins.viz.plots import save_animation, save_original_recon_error_panel

    out_dir = REPORT_DIR / "learning_best_animations"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for run in train_runs:
        train_dir = Path(run["train_run"])
        best_model = (train_dir / "comparison" / "best_model.txt").read_text(encoding="utf-8").strip()
        model_dir = train_dir / "models" / best_model
        model_meta = json.loads((model_dir / "states" / "model_meta.json").read_text(encoding="utf-8"))
        decomp_run = Path(model_meta["upstream_decomp_run"])
        upstream_case = model_meta["upstream_case"]
        results = load_joblib(decomp_run / "cases" / upstream_case / "outputs" / "decomp_results.joblib")
        decomposer = load_joblib(decomp_run / "cases" / upstream_case / "states" / "decomposer" / "state.joblib")
        domain = recover_domain_from_decomposer(decomposer)
        pred_by_sample = joblib.load(model_dir / "outputs" / "pred_by_sample.joblib")
        by_id = {r["sample_id"]: r for r in results}
        for sample_id in REPRESENTATIVE_SAMPLE_IDS:
            if sample_id not in by_id or sample_id not in pred_by_sample:
                continue
            r = by_id[sample_id]
            pred = pred_by_sample[sample_id]
            stem = f"{upstream_case}_{best_model}_{sample_id}"
            mid = len(r["time"]) // 2
            save_original_recon_error_panel(out_dir / f"{stem}_panel.png", r["true_field"][mid], pred[mid], domain, float(r["time"][mid]), title=stem)
            save_animation(out_dir / f"{stem}.gif", r["true_field"], pred, domain, r["time"], title=stem, fps=8)
            generated.append(out_dir / f"{stem}.gif")
    return generated


def rel(path: Path, base: Path) -> str:
    return Path(os.path.relpath(Path(path).resolve(), base.resolve())).as_posix()


def write_overall_report(decomp_dir: Path, train_runs: list[dict[str, Any]], infer_dir: Path, learning_gifs: list[Path]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(REPORT_DIR / "split_summary.csv")
    selected = pd.read_csv(REPORT_DIR / "selected_decomposers.csv")
    overall = pd.read_csv(REPORT_DIR / "overall_model_leaderboard.csv")
    decomp_lb = pd.read_csv(decomp_dir / "comparison" / "leaderboard.csv")
    infer_summary = json.loads((infer_dir / "outputs" / "inference_summary.json").read_text(encoding="utf-8"))

    decomp_gifs: list[Path] = []
    for case in decomp_lb["case"].astype(str).tolist():
        for sample_id in REPRESENTATIVE_SAMPLE_IDS:
            p = decomp_dir / "cases" / case / "plots" / f"{sample_id}_animation.gif"
            if p.exists():
                decomp_gifs.append(p)

    report_path = REPORT_DIR / "cylinder_flow_u_star_full_report.html"
    sections = [
        "<h1>Cylinder Flow u_star Full Pipeline Report</h1>",
        "<h2>Dataset Split</h2>",
        split.to_html(index=False),
        "<h2>Decomposition Leaderboard</h2>",
        decomp_lb.to_html(index=False),
        "<h2>Selected Decomposers and k</h2>",
        selected.to_html(index=False),
        "<h2>Learning Overall Leaderboard</h2>",
        overall.to_html(index=False),
        "<h2>Inference at Re=121.0</h2>",
        f"<pre>{html.escape(json.dumps(infer_summary, indent=2))}</pre>",
        f"<p>Prediction CSV: {html.escape(rel(infer_dir / 'outputs' / 'pred_field.csv', REPORT_DIR))}</p>",
    ]
    if decomp_gifs:
        sections.append("<h2>Representative Decomposition Animations</h2>")
        for p in decomp_gifs:
            sections.append(f"<figure><img src='{html.escape(rel(p, REPORT_DIR))}' width='720'><figcaption>{html.escape(p.stem)}</figcaption></figure>")
    if learning_gifs:
        sections.append("<h2>Best Learning Animations</h2>")
        for p in learning_gifs:
            sections.append(f"<figure><img src='{html.escape(rel(p, REPORT_DIR))}' width='720'><figcaption>{html.escape(p.stem)}</figcaption></figure>")
    pred_gif = infer_dir / "plots" / "pred_animation.gif"
    if pred_gif.exists():
        sections.append("<h2>Inference Animation</h2>")
        sections.append(f"<figure><img src='{html.escape(rel(pred_gif, REPORT_DIR))}' width='720'><figcaption>Re=121.0 prediction</figcaption></figure>")
    report_path.write_text("<html><meta charset='utf-8'><body>" + "\n".join(sections) + "</body></html>", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full cylinder-flow u_star nsmd pipeline.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse workflow outputs that already exist.")
    parser.add_argument("--skip-learning-animations", action="store_true", help="Do not generate extra best-model learning GIFs.")
    args = parser.parse_args()

    decomp_dir, train_runs, infer_dir = run_nsmd_workflows(skip_existing=args.skip_existing)
    learning_gifs = [] if args.skip_learning_animations else generate_best_learning_animations(train_runs)
    report = write_overall_report(decomp_dir, train_runs, infer_dir, learning_gifs)
    print(f"[cylinder-pipeline] report={report}")


if __name__ == "__main__":
    main()
