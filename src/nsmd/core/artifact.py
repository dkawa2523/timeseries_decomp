from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from omegaconf import OmegaConf


def make_run_dir(output_root: str | Path, workflow: str, run_name: str | None = None) -> Path:
    root = Path(output_root) / workflow
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = run_name or ts
    run_dir = root / name
    # Avoid overwriting repeated smoke runs in the same second.
    if run_dir.exists():
        i = 1
        while (root / f"{name}_{i}").exists():
            i += 1
        run_dir = root / f"{name}_{i}"
    run_dir.mkdir(parents=True, exist_ok=False)
    update_latest_pointer(root, run_dir)
    return run_dir


def update_latest_pointer(root: Path, run_dir: Path) -> None:
    """Update latest symlink when possible and always write a text fallback."""
    latest = root / "latest"
    latest_txt = root / "latest.txt"
    latest_txt.write_text(str(run_dir.resolve()), encoding="utf-8")
    try:
        if latest.exists() or latest.is_symlink():
            if latest.is_symlink():
                latest.unlink()
            else:
                return
        latest.symlink_to(run_dir.resolve(), target_is_directory=True)
    except Exception:
        # Windows environments often disallow symlinks. Callers can resolve latest.txt.
        return


def publish_latest_fallback(run_dir: Path) -> None:
    """Mirror the run to latest only when symlinks are unavailable.

    The mirror is marked so we never delete a user-created latest directory.
    """
    root = run_dir.parent
    latest = root / "latest"
    latest_txt = root / "latest.txt"
    if latest.is_symlink():
        return
    if latest_txt.exists():
        target = Path(latest_txt.read_text(encoding="utf-8").strip())
        if target.resolve() != run_dir.resolve():
            return
    marker = latest / ".nsmd_latest_fallback"
    if latest.exists():
        if not marker.exists():
            return
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)
    (latest / ".nsmd_latest_fallback").write_text(str(run_dir.resolve()), encoding="utf-8")


def resolve_run_path(path: str | Path) -> Path:
    """Resolve a run directory, including latest.txt fallback for non-symlink hosts."""
    p = Path(path)
    if p.name == "latest":
        latest_txt = p.parent / "latest.txt"
        if latest_txt.exists():
            target = Path(latest_txt.read_text(encoding="utf-8").strip())
            return target.resolve() if target.exists() else target
    if p.exists():
        return p.resolve()
    return p


def ensure_dirs(run_dir: Path, *parts: str) -> Path:
    p = run_dir.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def save_joblib(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    return joblib.load(path)


def save_config(run_dir: Path, cfg: Any) -> None:
    out = ensure_dirs(run_dir, "configuration") / "resolved.yaml"
    OmegaConf.save(config=cfg, f=str(out))


def save_run_manifest(run_dir: Path, workflow: str, cfg: Any, extra: dict[str, Any] | None = None) -> None:
    data: dict[str, Any] = {
        "workflow": workflow,
        "run_dir": str(run_dir.resolve()),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if extra:
        data.update(extra)
    save_json(run_dir / "run_manifest.json", data)


def save_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
