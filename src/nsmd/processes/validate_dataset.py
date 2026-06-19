from __future__ import annotations

from pathlib import Path

import pandas as pd

from nsmd.core.artifact import ensure_dirs, save_config, save_df, save_json, save_run_manifest
from nsmd.core.types import RunContext
from nsmd.pipeline.run_helpers import load_dataset_and_domain
from nsmd.plugins.viz.plots import save_domain_preview, write_html_report


def run(ctx: RunContext) -> Path:
    cfg = ctx.cfg
    run_dir = ctx.run_dir
    save_config(run_dir, cfg)
    save_run_manifest(run_dir, "validate_dataset", cfg)
    domain, dataset, manifest = load_dataset_and_domain(cfg, base_dir=Path.cwd())

    save_json(ensure_dirs(run_dir, "inputs") / "dataset_manifest.json", manifest)
    qdf = pd.DataFrame(dataset.meta.get("quality", []))
    save_df(ensure_dirs(run_dir, "outputs") / "data_quality.csv", qdf)
    save_domain_preview(ensure_dirs(run_dir, "plots") / "domain_preview.png", domain)
    html = qdf.to_html(index=False) if not qdf.empty else "<p>No samples.</p>"
    warning_html = pd.DataFrame(manifest.get("config_warnings", [])).to_html(index=False) if manifest.get("config_warnings") else "<p>No config warnings.</p>"
    write_html_report(run_dir / "validate_report.html", "Dataset validation", [("Data quality", html), ("Config warnings", warning_html), ("Domain", "<img src='plots/domain_preview.png' width='500'>")])
    return run_dir
