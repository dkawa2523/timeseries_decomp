from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nsmd.core.config import collect_config_warnings, load_cli_config
from nsmd.data import load_csv_dataset
from nsmd.domain import build_domain
from nsmd.pipeline.mode_sets import parse_mode_indices
from nsmd.plugins.train_preprocess.standardize import StandardizeKPreprocess
from nsmd.run import main


def test_smoke_end_to_end(tmp_path: Path):
    # Use the bundled demo data and keep the smoke run tiny.
    out = tmp_path / "runs"
    main([
        "preset=decomp_mvp",
        "dataset.condition_csv=examples/data/conditions.csv",
        "domain=rectangle",
        "domain.grid.nx=16",
        "domain.grid.ny=16",
        f"project.output_root={out}",
        "viz.make_animation=false",
        "cases=[{name: pod_svd, mode_preprocess: basic, decompose: pod_svd}]",
    ])
    decomp_run = out / "decomp_compare" / "latest"
    assert (decomp_run / "comparison" / "leaderboard.csv").exists()
    assert (decomp_run / "comparison" / "metrics_by_regime_all.csv").exists()
    assert (decomp_run / "comparison" / "mode_set_leaderboard.csv").exists()
    assert (decomp_run / "comparison" / "recommended_mode_sets.csv").exists()
    assert (decomp_run / "cases" / "pod_svd" / "states" / "decomposer" / "diagnostics_meta.json").exists()
    assert (decomp_run / "run_manifest.json").exists()

    main([
        "preset=train_mvp",
        f"upstream.decomp_run={decomp_run}",
        "upstream.case=pod_svd",
        "upstream.mode_set=recommended",
        f"project.output_root={out}",
        "viz.make_animation=false",
        "models=[{name: ridge, model: ridge}]",
    ])
    train_run = out / "train_compare" / "latest"
    lb = pd.read_csv(train_run / "comparison" / "model_leaderboard.csv")
    assert not lb.empty
    assert (train_run / "comparison" / "field_metrics_by_regime_all.csv").exists()
    assert (train_run / "run_manifest.json").exists()
    recommended = pd.read_csv(decomp_run / "cases" / "pod_svd" / "outputs" / "mode_set_leaderboard.csv")
    recommended_row = recommended[recommended["recommended"].astype(str).str.lower().isin({"true", "1", "yes"})].iloc[0]
    expected_indices = parse_mode_indices(recommended_row["selected_mode_indices"])
    meta = json.loads((train_run / "models" / "ridge" / "states" / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["mode_set"]["applied"] is True
    assert meta["train_preprocess"]["selected_mode_indices"] == expected_indices

    main([
        "preset=train_mvp",
        f"upstream.decomp_run={decomp_run}",
        "upstream.case=pod_svd",
        "upstream.mode_set=recommended",
        "train_preprocess.mode_indices=[0]",
        f"project.output_root={out}",
        "project.run_name=train_explicit_indices",
        "viz.make_animation=false",
        "models=[{name: ridge, model: ridge}]",
    ])
    explicit_run = out / "train_compare" / "train_explicit_indices"
    explicit_meta = json.loads((explicit_run / "models" / "ridge" / "states" / "model_meta.json").read_text(encoding="utf-8"))
    assert explicit_meta["mode_set"]["applied"] is False
    assert explicit_meta["train_preprocess"]["selected_mode_indices"] == [0]

    main([
        "preset=infer_single",
        f"upstream.train_run={train_run}",
        "upstream.model_case=best",
        "query.condition_csv=examples/data/query_condition.csv",
        f"project.output_root={out}",
        "outputs.make_animation=false",
        "time.num=5",
    ])
    infer_run = out / "infer_single" / "latest"
    assert (infer_run / "outputs" / "pred_field.csv").exists()
    assert (infer_run / "outputs" / "inference_summary.json").exists()


def test_config_override_warning_is_reportable():
    cfg = load_cli_config(["preset=decomp_mvp", "unexpected.option=1", "cases=[{name: a, mode_preprocess: basic, decompose: pod_svd, typo: true}]"])
    warnings = collect_config_warnings(cfg)
    paths = {w["path"] for w in warnings}
    assert "unexpected" in paths
    assert "cases[0].typo" in paths


def test_domain_mask_shapes():
    domain = build_domain({"name": "disk", "grid": {"nx": 9, "ny": 9}, "bounds": {"x_min": -1, "x_max": 1, "y_min": -1, "y_max": 1}, "mask": {"type": "disk"}, "center": {"x": 0, "y": 0}, "radius": 1.0})
    assert domain.shape == (9, 9)
    assert 0 < domain.n_valid < 81


def test_complex_coeff_pack_round_trip():
    pre = StandardizeKPreprocess(k=2, scale_X=False, scale_Y=False)
    X = np.ones((3, 2))
    coeff = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j], [9 + 10j, 11 + 12j]])
    _, packed = pre.fit_transform(X, coeff)
    restored = pre.inverse_transform_Y(packed)
    assert np.allclose(restored, coeff)


def test_coeff_rms_mode_selection_expands_back_to_full_coeff():
    pre = StandardizeKPreprocess(k=2, mode_selection="coeff_rms", scale_X=False, scale_Y=False)
    X = np.ones((4, 2))
    coeff = np.array(
        [
            [0.1, 10.0, 0.2, 5.0],
            [0.1, 11.0, 0.2, 5.5],
            [0.1, 12.0, 0.2, 6.0],
            [0.1, 13.0, 0.2, 6.5],
        ]
    )
    _, packed = pre.fit_transform(X, coeff)
    restored = pre.inverse_transform_Y(packed)
    assert pre.selected_mode_indices == [1, 3]
    assert packed.shape == (4, 2)
    assert restored.shape == coeff.shape
    assert np.allclose(restored[:, [1, 3]], coeff[:, [1, 3]])
    assert np.allclose(restored[:, [0, 2]], 0.0)


def test_unknown_workflow_fails(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown workflow"):
        main(["workflow=missing", f"project.output_root={tmp_path}"])


def test_dataset_validation_rejects_duplicate_sample_ids(tmp_path: Path):
    condition_csv = tmp_path / "conditions.csv"
    pd.DataFrame(
        [
            {"sample_id": "case_001", "field_csv": "missing.csv", "split": "train", "Re": 100.0},
            {"sample_id": "case_001", "field_csv": "missing.csv", "split": "test", "Re": 200.0},
        ]
    ).to_csv(condition_csv, index=False)
    domain = build_domain({"name": "rectangle", "grid": {"nx": 4, "ny": 4}, "mask": {"type": "full"}})
    with pytest.raises(ValueError, match="duplicate sample_id"):
        load_csv_dataset({"condition_csv": condition_csv}, domain)
