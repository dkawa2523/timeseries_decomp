from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from nsmd.core.types import DomainSpec


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def build_domain(cfg: Any, base_dir: str | Path = ".") -> DomainSpec:
    d = _cfg_to_dict(cfg)
    name = d.get("name", "rectangle")
    grid = d.get("grid", {})
    nx = int(grid.get("nx", 64))
    ny = int(grid.get("ny", 64))
    bounds = d.get("bounds", {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0})
    x = np.linspace(float(bounds["x_min"]), float(bounds["x_max"]), nx)
    y = np.linspace(float(bounds["y_min"]), float(bounds["y_max"]), ny)
    xx, yy = np.meshgrid(x, y)

    mask_cfg = d.get("mask", {"type": "full"})
    mask_type = mask_cfg.get("type", "full")
    if mask_type == "full":
        mask = np.ones((ny, nx), dtype=bool)
    elif mask_type == "disk":
        center = d.get("center", {"x": 0.0, "y": 0.0})
        radius = float(d.get("radius", 1.0))
        mask = (xx - float(center["x"])) ** 2 + (yy - float(center["y"])) ** 2 <= radius**2
    elif mask_type == "file":
        path = Path(str(mask_cfg["path"]))
        if not path.is_absolute():
            path = Path(base_dir) / path
        raw = np.load(path)
        if raw.shape != (ny, nx):
            # Nearest resize without adding image dependencies.
            iy = np.round(np.linspace(0, raw.shape[0] - 1, ny)).astype(int)
            ix = np.round(np.linspace(0, raw.shape[1] - 1, nx)).astype(int)
            raw = raw[np.ix_(iy, ix)]
        mask = raw == mask_cfg.get("valid_value", 1)
    else:
        raise ValueError(f"Unknown mask type: {mask_type}")

    weights_type = d.get("weights", {}).get("type", "uniform")
    if weights_type in {"uniform", "area"}:
        # The constant factor cancels for relative metrics. Keep simple.
        weights = np.ones((ny, nx), dtype=float)
    else:
        raise ValueError(f"Unknown weights type: {weights_type}")
    weights = np.where(mask, weights, 0.0)

    return DomainSpec(name=name, x=xx, y=yy, mask=mask, weights=weights, meta=d)
