from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


FIELD_KEYS = {"u_star", "v_star", "p_star", "speed_star"}
DEFAULT_CONDITION_COLS = ["Re_case"]
CASE_METADATA_COLUMNS = [
    "case_id",
    "split",
    "Re_case",
    "rho",
    "U_mean",
    "R",
    "D",
    "H",
    "L",
    "W",
    "mu",
    "nu",
    "mesh_id",
    "time_setting_id",
    "status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the cylinder_flow_Re100_142_v1_56cases fixed-grid NPZ files "
            "into the nsmd CSV-table dataset layout."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("cylinder_flow_Re100_142_v1_56cases"),
        help="Source cylinder flow dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("prepared_datasets/cylinder_flow_Re100_142_v1_56cases_u_star_64x16_t194"),
        help="Output directory for the nsmd-compatible dataset.",
    )
    parser.add_argument(
        "--value",
        choices=sorted(FIELD_KEYS),
        default="u_star",
        help="Scalar field to expose as the nsmd field value f.",
    )
    parser.add_argument("--target-nx", type=int, default=64, help="Output grid size in x.")
    parser.add_argument("--target-ny", type=int, default=16, help="Output grid size in y.")
    parser.add_argument("--time-stride", type=int, default=1, help="Keep every Nth time sample.")
    parser.add_argument(
        "--include-solid",
        action="store_true",
        help="Write solid-mask points too. By default only fluid points are written.",
    )
    parser.add_argument(
        "--plain-csv",
        action="store_true",
        help="Write field CSVs without gzip compression.",
    )
    parser.add_argument(
        "--condition-cols",
        nargs="+",
        default=DEFAULT_CONDITION_COLS,
        help="Condition columns expected by nsmd learning/inference.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the output directory before writing.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], path: Path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def read_source_tables(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cases_path = source / "cases.csv"
    times_path = source / "times.csv"
    quality_path = source / "quality.csv"
    cases = pd.read_csv(cases_path, dtype={"case_id": str})
    times = pd.read_csv(times_path)
    quality = pd.read_csv(quality_path, dtype={"case_id": str}) if quality_path.exists() else pd.DataFrame()
    require_columns(cases, CASE_METADATA_COLUMNS, cases_path)
    require_columns(times, ["time_id", "t"], times_path)
    if not quality.empty:
        require_columns(quality, ["case_id", "status", "npz_ok"], quality_path)
    return cases, times, quality


def make_target_grid(raw_x: np.ndarray, raw_y: np.ndarray, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    if nx < 2 or ny < 2:
        raise ValueError("--target-nx and --target-ny must be at least 2")
    x = np.linspace(float(raw_x.min()), float(raw_x.max()), nx)
    y = np.linspace(float(raw_y.min()), float(raw_y.max()), ny)
    return x, y


def nearest_mask(mask: np.ndarray, raw_x: np.ndarray, raw_y: np.ndarray, target_x: np.ndarray, target_y: np.ndarray) -> np.ndarray:
    ix = np.searchsorted(raw_x, target_x)
    ix = np.clip(ix, 1, len(raw_x) - 1)
    left_x = raw_x[ix - 1]
    right_x = raw_x[ix]
    ix = np.where(np.abs(target_x - left_x) <= np.abs(right_x - target_x), ix - 1, ix)

    iy = np.searchsorted(raw_y, target_y)
    iy = np.clip(iy, 1, len(raw_y) - 1)
    left_y = raw_y[iy - 1]
    right_y = raw_y[iy]
    iy = np.where(np.abs(target_y - left_y) <= np.abs(right_y - target_y), iy - 1, iy)
    return mask[np.ix_(iy, ix)].astype(bool)


def source_field(npz: np.lib.npyio.NpzFile, value_key: str) -> np.ndarray:
    if value_key == "speed_star":
        return np.sqrt(npz["u_star"].astype(np.float32) ** 2 + npz["v_star"].astype(np.float32) ** 2)
    return npz[value_key]


def resample_field(field: np.ndarray, raw_x: np.ndarray, raw_y: np.ndarray, target_x: np.ndarray, target_y: np.ndarray) -> np.ndarray:
    if field.shape[1:] == (len(target_y), len(target_x)) and np.allclose(raw_x, target_x) and np.allclose(raw_y, target_y):
        return field.astype(np.float32, copy=False)

    target_xx, target_yy = np.meshgrid(target_x, target_y)
    points = np.column_stack([target_yy.ravel(), target_xx.ravel()])
    out = np.empty((field.shape[0], len(target_y), len(target_x)), dtype=np.float32)
    for i in range(field.shape[0]):
        interp = RegularGridInterpolator(
            (raw_y, raw_x),
            field[i],
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        out[i] = interp(points).reshape(len(target_y), len(target_x)).astype(np.float32)
    return out


def write_field_csv(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    field: np.ndarray,
    fluid_mask: np.ndarray,
    *,
    include_solid: bool,
    gzip_fields: bool,
) -> int:
    xx, yy = np.meshgrid(x, y)
    point_mask = np.ones_like(fluid_mask, dtype=bool) if include_solid else fluid_mask.astype(bool)
    x_flat = xx[point_mask].astype(np.float32)
    y_flat = yy[point_mask].astype(np.float32)
    values = field[:, point_mask].reshape(-1)
    n_points = len(x_flat)
    df = pd.DataFrame(
        {
            "x": np.tile(x_flat, len(times)),
            "y": np.tile(y_flat, len(times)),
            "t": np.repeat(times.astype(np.float64), n_points),
            "f": values.astype(np.float32, copy=False),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if gzip_fields:
        df.to_csv(path, index=False, compression="gzip")
    else:
        df.to_csv(path, index=False)
    return int(len(df))


def write_yaml(path: Path, payload: dict[str, object]) -> None:
    lines: list[str] = []

    def emit_value(key: str, value: object, indent: int = 0) -> None:
        prefix = " " * indent
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            for child_key, child_value in value.items():
                emit_value(str(child_key), child_value, indent + 2)
        elif isinstance(value, list):
            joined = ", ".join(str(v) for v in value)
            lines.append(f"{prefix}{key}: [{joined}]")
        elif isinstance(value, str):
            lines.append(f"{prefix}{key}: {value}")
        elif isinstance(value, bool):
            lines.append(f"{prefix}{key}: {str(value).lower()}")
        elif value is None:
            lines.append(f"{prefix}{key}: null")
        else:
            lines.append(f"{prefix}{key}: {value}")

    for k, v in payload.items():
        emit_value(k, v)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_if_exists(source: Path, output: Path, names: Iterable[str]) -> None:
    metadata_dir = output / "source_metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = source / name
        if src.exists():
            shutil.copy2(src, metadata_dir / name)


def main() -> None:
    args = parse_args()
    if args.time_stride < 1:
        raise ValueError("--time-stride must be >= 1")
    source = args.source.resolve()
    output = args.output.resolve()
    if args.clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    cases, _, quality = read_source_tables(source)
    if not quality.empty:
        ok_cases = set(quality[(quality["status"] == "success") & (quality["npz_ok"].astype(bool))]["case_id"])
        cases = cases[cases["case_id"].isin(ok_cases)].copy()
    if cases.empty:
        raise ValueError("No source cases are available for conversion")

    first_case = str(cases.iloc[0]["case_id"])
    first_npz_path = source / "fixed_grid" / f"fields_case_{first_case}.npz"
    with np.load(first_npz_path) as first:
        raw_x = first["x"].astype(float)
        raw_y = first["y"].astype(float)
        raw_fluid_mask = first["fluid_mask"].astype(bool)

    target_x, target_y = make_target_grid(raw_x, raw_y, args.target_nx, args.target_ny)
    target_mask = nearest_mask(raw_fluid_mask, raw_x, raw_y, target_x, target_y)
    np.save(output / "fluid_mask.npy", target_mask.astype(np.uint8))
    np.save(output / "solid_mask.npy", (~target_mask).astype(np.uint8))

    grid_xx, grid_yy = np.meshgrid(target_x, target_y)
    grid_df = pd.DataFrame(
        {
            "point_id": np.arange(grid_xx.size, dtype=int),
            "ix": np.tile(np.arange(args.target_nx, dtype=int), args.target_ny),
            "iy": np.repeat(np.arange(args.target_ny, dtype=int), args.target_nx),
            "x": grid_xx.ravel(),
            "y": grid_yy.ravel(),
            "fluid_mask": target_mask.ravel().astype(int),
            "solid_mask": (~target_mask).ravel().astype(int),
        }
    )
    grid_df.to_csv(output / "grid_points.csv", index=False)

    condition_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    field_suffix = ".csv" if args.plain_csv else ".csv.gz"
    for _, case in cases.iterrows():
        case_id = str(case["case_id"])
        npz_path = source / "fixed_grid" / f"fields_case_{case_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path) as npz:
            raw_time = npz["time"].astype(float) if "time" in npz.files else npz["t"].astype(float)
            time_idx = np.arange(0, len(raw_time), args.time_stride)
            times = raw_time[time_idx]
            field = source_field(npz, args.value)[time_idx]
            field = resample_field(field, npz["x"].astype(float), npz["y"].astype(float), target_x, target_y)

        sample_id = f"case_{case_id}"
        field_rel = Path("fields") / f"{sample_id}{field_suffix}"
        n_rows = write_field_csv(
            output / field_rel,
            target_x,
            target_y,
            times,
            field,
            target_mask,
            include_solid=args.include_solid,
            gzip_fields=not args.plain_csv,
        )
        row = {
            "sample_id": sample_id,
            "field_csv": field_rel.as_posix(),
            "split": str(case["split"]),
        }
        for col in CASE_METADATA_COLUMNS:
            if col in {"case_id", "split", "status"}:
                continue
            row[col] = case[col]
        condition_rows.append(row)
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "source_npz": str(npz_path.relative_to(source)),
                "field_csv": field_rel.as_posix(),
                "value": args.value,
                "n_rows": n_rows,
                "n_time": len(times),
                "nx": args.target_nx,
                "ny": args.target_ny,
                "fluid_points": int(target_mask.sum()),
            }
        )

    pd.DataFrame(condition_rows).to_csv(output / "conditions.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(output / "dataset_manifest.csv", index=False)
    pd.DataFrame([{"Re_case": float(cases["Re_case"].median())}]).to_csv(output / "query_condition.csv", index=False)

    dataset_config = {
        "name": "cylinder_flow_re100_142_csv",
        "condition_csv": (output / "conditions.csv").relative_to(Path.cwd()).as_posix()
        if output.is_relative_to(Path.cwd())
        else str(output / "conditions.csv"),
        "sample_id_col": "sample_id",
        "field_path_col": "field_csv",
        "split_col": "split",
        "condition_cols": args.condition_cols,
        "field_schema": {"x_col": "x", "y_col": "y", "t_col": "t", "value_col": "f"},
        "cache": {"enabled": False},
    }
    domain_config = {
        "name": "cylinder_flow_re100_142",
        "bounds": {
            "x_min": float(target_x.min()),
            "x_max": float(target_x.max()),
            "y_min": float(target_y.min()),
            "y_max": float(target_y.max()),
        },
        "grid": {"nx": args.target_nx, "ny": args.target_ny},
        "mask": {
            "type": "file",
            "path": (output / "fluid_mask.npy").relative_to(Path.cwd()).as_posix()
            if output.is_relative_to(Path.cwd())
            else str(output / "fluid_mask.npy"),
            "valid_value": 1,
        },
        "weights": {"type": "area"},
        "boundary": {"x": "none", "y": "none"},
    }
    write_yaml(output / "dataset_config.yaml", dataset_config)
    write_yaml(output / "domain_config.yaml", domain_config)
    copy_if_exists(
        source,
        output,
        [
            "README.md",
            "cases.csv",
            "times.csv",
            "quality.csv",
            "scalar_targets.csv",
            "scalars_timeseries.csv",
            "run_summary.json",
        ],
    )

    summary = {
        "source": str(source),
        "output": str(output),
        "value": args.value,
        "n_cases": int(len(cases)),
        "target_nx": args.target_nx,
        "target_ny": args.target_ny,
        "time_stride": args.time_stride,
        "n_time": int(len(raw_time[:: args.time_stride])),
        "include_solid": bool(args.include_solid),
        "field_files_gzip": not args.plain_csv,
        "condition_cols": args.condition_cols,
    }
    (output / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "\n".join(
            [
                "# Prepared Cylinder Flow Dataset",
                "",
                "This directory was generated by `tools/prepare_cylinder_flow_dataset.py`.",
                "",
                f"- Source: `{source.name}`",
                f"- Field value exposed as `f`: `{args.value}`",
                f"- Cases: {len(cases)}",
                f"- Grid: {args.target_nx} x {args.target_ny}",
                f"- Time stride: {args.time_stride}",
                f"- Field files: `fields/*.csv.gz`" if not args.plain_csv else "- Field files: `fields/*.csv`",
                f"- Condition columns: {', '.join(args.condition_cols)}",
                "",
                "Use `dataset_config.yaml` and `domain_config.yaml`, or the matching files under `configs/`, with the nsmd CLI.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
