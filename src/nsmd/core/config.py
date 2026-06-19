from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

CONFIG_GROUPS = {"dataset", "domain", "mode_preprocess", "decompose", "train_preprocess", "model", "eval", "viz"}
TOP_LEVEL_KEYS = {
    "preset",
    "seed",
    "project",
    "workflow",
    "dataset",
    "domain",
    "mode_preprocess",
    "decompose",
    "train_preprocess",
    "model",
    "eval",
    "viz",
    "rank_sweep",
    "mode_sets",
    "cases",
    "upstream",
    "models",
    "selection",
    "query",
    "time",
    "outputs",
    "report",
}
CASE_KEYS = {"name", "mode_preprocess", "decompose"}
MODEL_CASE_KEYS = {"name", "model"}


def config_dir() -> Path:
    cwd = Path.cwd() / "configs"
    if cwd.exists():
        return cwd
    return Path(__file__).resolve().parents[3] / "configs"


def load_group(group: str, name: str) -> Any:
    path = config_dir() / group / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config group not found: {group}/{name} at {path}")
    return OmegaConf.load(path)


def _resolve_loads(obj: Any) -> Any:
    if isinstance(obj, str) and obj.startswith("${load:") and obj.endswith("}"):
        body = obj[len("${load:") : -1]
        group, name = body.split("/", 1)
        return _resolve_loads(OmegaConf.to_container(load_group(group, name), resolve=False))
    if isinstance(obj, dict):
        return {k: _resolve_loads(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_loads(v) for v in obj]
    return obj


def parse_value(value: str) -> Any:
    # Parse simple Hydra-like CLI literals while keeping plain strings as strings.
    import yaml

    try:
        parsed = yaml.safe_load(value)
    except Exception:
        return value
    return value if parsed is None and value not in {"null", "None", "~"} else parsed


def load_cli_config(argv: list[str]) -> Any:
    preset = "decomp_mvp"
    overrides: list[tuple[str, str]] = []
    for arg in argv:
        if "=" not in arg:
            continue
        key, val = arg.split("=", 1)
        if key == "preset":
            preset = val
        else:
            overrides.append((key, val))
    base = OmegaConf.load(config_dir() / "config.yaml")
    preset_cfg = OmegaConf.load(config_dir() / "preset" / f"{preset}.yaml")
    raw = OmegaConf.merge(base, preset_cfg)
    raw = OmegaConf.create(_resolve_loads(OmegaConf.to_container(raw, resolve=False)))

    # First apply config-group overrides such as domain=disk.
    remaining: list[tuple[str, str]] = []
    for key, val in overrides:
        if key in CONFIG_GROUPS:
            raw[key] = load_group(key, val)
        else:
            remaining.append((key, val))
    for key, val in remaining:
        OmegaConf.update(raw, key, parse_value(val), merge=True)
    return raw


def collect_config_warnings(cfg: Any) -> list[dict[str, str]]:
    data = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(data, dict):
        return [{"path": "<root>", "message": "configuration is not a mapping"}]
    warnings: list[dict[str, str]] = []
    for key in sorted(set(data) - TOP_LEVEL_KEYS):
        warnings.append({"path": str(key), "message": "unknown top-level config key"})
    for idx, case in enumerate(data.get("cases", []) or []):
        if isinstance(case, dict):
            for key in sorted(set(case) - CASE_KEYS):
                warnings.append({"path": f"cases[{idx}].{key}", "message": "unknown decomposition case key"})
    for idx, model in enumerate(data.get("models", []) or []):
        if isinstance(model, dict):
            for key in sorted(set(model) - MODEL_CASE_KEYS):
                warnings.append({"path": f"models[{idx}].{key}", "message": "unknown model case key"})
    return warnings
