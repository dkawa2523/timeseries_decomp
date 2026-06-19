from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from nsmd.core.artifact import load_joblib, resolve_run_path, save_df
from nsmd.pipeline.run_helpers import load_dataset_and_domain, recover_domain_from_decomposer
from nsmd.plugins.viz.plots import save_field_animation, write_html_report


ROOT = Path("runs/cylinder_flow_u_star_full")
DECOMP_RUN = resolve_run_path(ROOT / "decomp_compare" / "latest")
OUT_DIR = ROOT / "overall_report" / "mode_diagnostics"
REPRESENTATIVE_SAMPLE_IDS = ["case_0006", "case_0034", "case_0055"]
MAX_MODES = 5


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in value)


def _clean_outputs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in [
        "mode_animation_*.gif",
        "mode_weight_*.png",
        "mode_energy_cumulative_*.png",
        "mode_diagnostics_report.html",
    ]:
        for path in OUT_DIR.glob(pattern):
            path.unlink(missing_ok=True)


def _decomp_case_dirs() -> list[Path]:
    cases_root = DECOMP_RUN / "cases"
    return sorted([p for p in cases_root.iterdir() if p.is_dir()])


def _save_weight_hist(path: Path, values: np.ndarray, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log10(values + 1e-12), bins=70, color="#2b7bb9", alpha=0.85)
    ax.set_xlabel("log10(|mode coefficient| + 1e-12)")
    ax.set_ylabel("count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _save_weight_by_index(path: Path, summary: pd.DataFrame, case: str) -> None:
    part = summary[summary["case"] == case].sort_values("mode_index")
    if part.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(part["mode_index"].astype(str), part["rms_abs_coeff"])
    ax.set_yscale("log")
    ax.set_xlabel("mode index")
    ax.set_ylabel("RMS |coefficient|")
    ax.set_title(f"{case} mode weight by index")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _save_cumulative_energy(path: Path, summary: pd.DataFrame, case: str) -> None:
    part = summary[summary["case"] == case].sort_values("mode_index")
    if part.empty:
        return
    prefix = part[["mode_index", "energy_fraction"]].copy()
    prefix["k"] = np.arange(1, len(prefix) + 1)
    prefix["cum_energy"] = prefix["energy_fraction"].cumsum().clip(upper=1.0)
    top = part.sort_values("energy_fraction", ascending=False).reset_index(drop=True)
    top["k"] = np.arange(1, len(top) + 1)
    top["cum_energy"] = top["energy_fraction"].cumsum().clip(upper=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(prefix["k"], prefix["cum_energy"], marker="o", label="prefix order")
    ax.plot(top["k"], top["cum_energy"], marker="o", label="top contribution order")
    ax.set_xlim(1, min(len(prefix), 64))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of modes")
    ax.set_ylabel("cumulative coefficient energy")
    ax.set_title(f"{case} cumulative mode contribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _mode_weight_summary(case: str, results: list[dict[str, Any]]) -> pd.DataFrame:
    coeffs = [np.asarray(r["coeff"]) for r in results if "coeff" in r]
    if not coeffs:
        return pd.DataFrame()
    n_modes = min(c.shape[1] for c in coeffs)
    abs_coeff = np.concatenate([np.abs(c[:, :n_modes]) for c in coeffs], axis=0)
    total_energy = float(np.nansum(abs_coeff**2)) + 1e-12
    rows = []
    for i in range(n_modes):
        values = abs_coeff[:, i]
        rows.append({
            "case": case,
            "mode_index": i,
            "mean_abs_coeff": float(np.nanmean(values)),
            "rms_abs_coeff": float(np.sqrt(np.nanmean(values**2))),
            "p95_abs_coeff": float(np.nanquantile(values, 0.95)),
            "max_abs_coeff": float(np.nanmax(values)),
            "energy_fraction": float(np.nansum(values**2) / total_energy),
        })
    return pd.DataFrame(rows)


def _representative_mode_indices(summary: pd.DataFrame, coeff_width: int) -> list[int]:
    if summary.empty:
        return list(range(min(MAX_MODES, coeff_width)))
    selected = (
        summary.sort_values(["energy_fraction", "rms_abs_coeff"], ascending=[False, False])["mode_index"]
        .astype(int)
        .head(min(MAX_MODES, coeff_width))
        .tolist()
    )
    return selected or list(range(min(MAX_MODES, coeff_width)))


def _windowed_mode_contribution(decomposer: Any, sample_pre: Any, mode_index: int, domain: Any) -> np.ndarray | None:
    if not getattr(decomposer, "models", None) or not getattr(decomposer, "windows", None):
        return None
    recon = np.zeros_like(sample_pre.field, dtype=float)
    counts = np.zeros(len(sample_pre.time), dtype=float)
    used = False
    for model, (start, end) in zip(decomposer.models, decomposer.windows):
        part = sample_pre.copy_with_field(sample_pre.field[start:end], {})
        coeff = model._coeff(part.field)
        if mode_index >= coeff.shape[1]:
            continue
        coeff_one = np.zeros_like(coeff)
        coeff_one[:, mode_index] = coeff[:, mode_index]
        contrib = model._recon_from_coeff(coeff_one, k=mode_index + 1)
        recon[start:end] += np.nan_to_num(contrib)
        counts[start:end] += 1.0
        used = True
    if not used:
        return None
    counts[counts == 0] = 1.0
    recon = recon / counts[:, None, None]
    recon[:, ~domain.mask] = np.nan
    return recon


def _mode_contribution(decomposer: Any, result: dict[str, Any], sample_pre: Any | None, mode_index: int, domain: Any) -> np.ndarray | None:
    if getattr(decomposer, "models", None) and sample_pre is not None:
        contrib = _windowed_mode_contribution(decomposer, sample_pre, mode_index, domain)
        if contrib is not None:
            return contrib
    coeff = np.asarray(result["coeff"])
    if mode_index >= coeff.shape[1]:
        return None
    coeff_one = np.zeros_like(coeff)
    coeff_one[:, mode_index] = coeff[:, mode_index]
    contrib = decomposer.inverse_transform(coeff_one, sample_meta=result.get("sample_meta", {}), k=mode_index + 1)
    contrib = np.asarray(contrib, dtype=float)
    contrib[:, ~domain.mask] = np.nan
    return contrib


def _image_grid(names: list[str], width: str = "48%") -> str:
    parts = []
    for name in names:
        parts.append(
            f"<figure style='display:inline-block;vertical-align:top;width:{width};min-width:360px;margin:8px'>"
            f"<img src='{name}' style='width:100%;border:1px solid #ddd'>"
            f"<figcaption>{name}</figcaption></figure>"
        )
    return "\n".join(parts)


def _animation_links(rows: list[dict[str, Any]]) -> str:
    df = pd.DataFrame(rows)
    if df.empty:
        return "<p>No mode animations were generated.</p>"
    df = df.copy()
    df["animation"] = df["file"].map(lambda x: f"<a href='{x}'>{x}</a>")
    return df[["case", "sample_id", "mode_index", "animation", "note"]].to_html(index=False, escape=False)


def main() -> None:
    _clean_outputs()
    cfg = OmegaConf.load(DECOMP_RUN / "configuration" / "resolved.yaml")
    domain, dataset, _manifest = load_dataset_and_domain(cfg, base_dir=Path.cwd())

    summary_parts: list[pd.DataFrame] = []
    plot_names: list[str] = []
    animation_rows: list[dict[str, Any]] = []

    for case_dir in _decomp_case_dirs():
        case = case_dir.name
        results = load_joblib(case_dir / "outputs" / "decomp_results.joblib")
        decomposer = load_joblib(case_dir / "states" / "decomposer" / "state.joblib")
        case_domain = recover_domain_from_decomposer(decomposer)
        preproc = load_joblib(case_dir / "states" / "mode_preprocess" / "state.joblib")
        ds_pre = preproc.transform(dataset)
        sample_pre_by_id = {s.sample_id: s for s in ds_pre.samples}

        summary = _mode_weight_summary(case, results)
        if not summary.empty:
            summary_parts.append(summary)
            coeffs = [np.asarray(r["coeff"]) for r in results if "coeff" in r]
            n_modes = min(c.shape[1] for c in coeffs)
            all_abs = np.concatenate([np.abs(c[:, :n_modes]).ravel() for c in coeffs])
            hist_name = f"mode_weight_hist_{_safe_name(case)}.png"
            by_index_name = f"mode_weight_by_index_{_safe_name(case)}.png"
            cumulative_name = f"mode_energy_cumulative_{_safe_name(case)}.png"
            _save_weight_hist(OUT_DIR / hist_name, all_abs, f"{case} mode weight histogram")
            _save_weight_by_index(OUT_DIR / by_index_name, summary, case)
            _save_cumulative_energy(OUT_DIR / cumulative_name, summary, case)
            plot_names.extend([cumulative_name, by_index_name, hist_name])

        by_id = {r["sample_id"]: r for r in results}
        is_windowed = bool(getattr(decomposer, "models", None))
        note = "windowed exact contribution" if is_windowed else "single-mode inverse contribution"
        for sample_id in REPRESENTATIVE_SAMPLE_IDS:
            result = by_id.get(sample_id)
            sample_pre = sample_pre_by_id.get(sample_id)
            if result is None:
                continue
            coeff = np.asarray(result["coeff"])
            for mode_index in _representative_mode_indices(summary, coeff.shape[1]):
                contrib = _mode_contribution(decomposer, result, sample_pre, mode_index, case_domain)
                if contrib is None:
                    continue
                name = f"mode_animation_{_safe_name(case)}_{sample_id}_mode_{mode_index:02d}.gif"
                save_field_animation(
                    OUT_DIR / name,
                    contrib,
                    case_domain,
                    result["time"],
                    title=f"{case} {sample_id} mode {mode_index}",
                    fps=8,
                    max_frames=48,
                )
                animation_rows.append({
                    "case": case,
                    "sample_id": sample_id,
                    "mode_index": mode_index,
                    "file": name,
                    "note": f"top contribution mode; {note}",
                })

        del results, decomposer, preproc, ds_pre
        gc.collect()

    summary_df = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    save_df(OUT_DIR / "mode_weight_summary.csv", summary_df)
    top_summary = summary_df.sort_values(["case", "energy_fraction"], ascending=[True, False]).groupby("case", as_index=False).head(8) if not summary_df.empty else summary_df

    note_html = """
    <p>Mode weights are summarized from |coefficient_n(t)| over all cases and time steps. Mode animations show the contribution from top coefficient-energy modes only, without adding back the mean field.</p>
    <p>For DMD and fixed-basis methods, the first modes are not necessarily the important modes. The cumulative plots compare prefix-order modes against contribution-ranked modes to avoid over-interpreting mode index order.</p>
    <p>For windowed decomposers, each window is reconstructed with the selected single mode and then averaged over overlapping windows.</p>
    """
    sections = [
        ("Notes", note_html),
        ("Top Mode Weights", top_summary.to_html(index=False) if not top_summary.empty else "<p>No weights.</p>"),
        ("Weight Plots", _image_grid(plot_names)),
        ("Mode Animations", _animation_links(animation_rows)),
    ]
    write_html_report(OUT_DIR / "mode_diagnostics_report.html", "Cylinder Flow u_star Mode Diagnostics", sections)
    print(f"Wrote mode diagnostics report to {OUT_DIR / 'mode_diagnostics_report.html'}")
    print(f"Generated {len(plot_names)} weight plots and {len(animation_rows)} mode animations")


if __name__ == "__main__":
    main()
