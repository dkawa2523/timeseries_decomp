from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import pandas as pd

from nsmd.core.artifact import ensure_dirs, load_joblib, save_config, save_joblib, save_json, save_run_manifest
from nsmd.core.types import RunContext
from nsmd.plugins.viz.plots import save_animation
from nsmd.pipeline.helpers import build_query_X, write_field_csv
from nsmd.pipeline.run_helpers import recover_domain_from_decomposer, resolve_upstream_run


def _resolve_latest(path: str | Path) -> Path:
    return resolve_upstream_run(path)


def run(ctx: RunContext) -> Path:
    cfg = ctx.cfg
    run_dir = ctx.run_dir
    save_config(run_dir, cfg)
    save_run_manifest(run_dir, "infer_single", cfg)

    train_run = _resolve_latest(cfg.upstream.train_run)
    model_case = str(cfg.upstream.model_case)
    if model_case == "best":
        best_file = train_run / "comparison" / "best_model.txt"
        if not best_file.exists():
            raise FileNotFoundError(f"best_model.txt not found: {best_file}")
        model_case = best_file.read_text(encoding="utf-8").strip()
    model_dir = train_run / "models" / model_case
    model = load_joblib(model_dir / "states" / "model.joblib")
    train_preproc = load_joblib(model_dir / "states" / "train_preprocess.joblib")
    model_meta = json.loads((model_dir / "states" / "model_meta.json").read_text(encoding="utf-8"))
    upstream_decomp_run = Path(model_meta["upstream_decomp_run"])
    upstream_case = model_meta["upstream_case"]
    case_dir = upstream_decomp_run / "cases" / upstream_case
    decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
    mode_preproc = load_joblib(case_dir / "states" / "mode_preprocess" / "state.joblib")
    domain = recover_domain_from_decomposer(decomposer)

    qdf = pd.read_csv(cfg.query.condition_csv)
    if len(qdf) != 1:
        raise ValueError("infer_single expects query.condition_csv with exactly one row")
    condition_cols = list(train_preproc.condition_cols)
    missing = [c for c in condition_cols if c not in qdf.columns]
    if missing:
        raise ValueError(f"query.condition_csv missing condition columns: {missing}")
    cond = {c: float(qdf.iloc[0][c]) for c in condition_cols}

    if cfg.time.mode == "linspace":
        times = np.linspace(float(cfg.time.start), float(cfg.time.stop), int(cfg.time.num))
    else:
        raise ValueError(f"Unknown infer time mode: {cfg.time.mode}")
    X_raw = build_query_X(train_preproc, cond, condition_cols, times)
    X = train_preproc.transform_X(X_raw)
    Y_scaled = model.predict(X)
    coeff = train_preproc.inverse_transform_Y(Y_scaled)
    pred_pre = decomposer.inverse_transform(coeff, sample_meta={})
    # For train_mean_field preprocessing, add back the fitted train mean. Other subtract modes are sample-specific and should not be used for unseen inference.
    add_back = mode_preproc.state.get("train_mean_field") if hasattr(mode_preproc, "state") else None
    pred = pred_pre + np.asarray(add_back)[None, :, :] if add_back is not None else pred_pre
    pred[:, ~domain.mask] = np.nan

    out_dir = ensure_dirs(run_dir, "outputs")
    np.savez_compressed(out_dir / "pred_field.npz", field=pred, time=times, x=domain.x, y=domain.y, mask=domain.mask)
    np.savez_compressed(out_dir / "pred_coeff.npz", coeff=coeff, time=times)
    if bool(cfg.outputs.get("save_field_csv", True)):
        write_field_csv(out_dir / "pred_field.csv", domain.x, domain.y, times, pred, value_col="f_pred")
    save_json(out_dir / "inference_summary.json", {"model_case": model_case, "upstream_case": upstream_case, "condition": cond, "n_time": len(times), "time_start": float(times[0]) if len(times) else None, "time_stop": float(times[-1]) if len(times) else None, "feature_names": getattr(train_preproc, "feature_names", []), "train_run": str(train_run), "upstream_decomp_run": str(upstream_decomp_run)})
    if bool(cfg.outputs.get("make_animation", True)):
        # For prediction-only animation, compare prediction to itself to reuse the panel layout.
        save_animation(ensure_dirs(run_dir, "plots") / "pred_animation.gif", pred, pred, domain, times, title=f"prediction {model_case}")
    save_joblib(out_dir / "state_refs.joblib", {"model": model, "train_preprocess": train_preproc, "decomposer": decomposer})
    return run_dir
