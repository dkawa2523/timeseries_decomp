from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from nsmd.core.artifact import resolve_run_path
from nsmd.core.config import collect_config_warnings
from nsmd.core.types import DomainSpec, SequenceDataset
from nsmd.data import dataset_manifest, load_csv_dataset
from nsmd.domain import build_domain


def load_dataset_and_domain(cfg: Any, *, base_dir: Path | None = None) -> tuple[DomainSpec, SequenceDataset, dict[str, Any]]:
    root = base_dir or Path.cwd()
    domain = build_domain(cfg.domain, base_dir=root)
    dataset = load_csv_dataset(cfg.dataset, domain)
    manifest = dataset_manifest(dataset)
    warnings = collect_config_warnings(cfg)
    if warnings:
        manifest["config_warnings"] = warnings
    return domain, dataset, manifest


def resolve_upstream_run(path: str | Path) -> Path:
    return resolve_run_path(path)


def recover_domain_from_decomposer(decomposer: Any) -> DomainSpec:
    domain = decomposer.domain if hasattr(decomposer, "domain") else None
    if domain is None and hasattr(decomposer, "models") and decomposer.models:
        domain = decomposer.models[0].domain
    if domain is None:
        raise RuntimeError("Cannot recover domain from decomposer state")
    return domain


def cfg_to_plain(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]

