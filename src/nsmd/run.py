from __future__ import annotations

import sys
from pathlib import Path

from nsmd.core.artifact import make_run_dir, publish_latest_fallback
from nsmd.core.config import load_cli_config
from nsmd.core.registry import import_builtin_plugins
from nsmd.core.types import RunContext


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = load_cli_config(argv)
    import_builtin_plugins()
    workflow = str(cfg.workflow)
    output_root = cfg.project.get("output_root", "runs")
    run_name = cfg.project.get("run_name", None)
    run_dir = make_run_dir(output_root, workflow, run_name)
    ctx = RunContext(run_dir=run_dir, cfg=cfg)
    if workflow == "validate_dataset":
        from nsmd.processes.validate_dataset import run
    elif workflow == "decomp_compare":
        from nsmd.processes.decomp_compare import run
    elif workflow == "train_compare":
        from nsmd.processes.train_compare import run
    elif workflow == "infer_single":
        from nsmd.processes.infer_single import run
    else:
        raise ValueError(f"Unknown workflow: {workflow}")
    out = run(ctx)
    publish_latest_fallback(out)
    print(f"[nsmd] workflow={workflow} completed: {out}")


if __name__ == "__main__":
    main()
