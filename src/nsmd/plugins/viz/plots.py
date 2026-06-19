from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsmd.core.types import DomainSpec


def save_domain_preview(path: Path, domain: DomainSpec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(domain.mask, origin="lower", extent=[domain.x.min(), domain.x.max(), domain.y.min(), domain.y.max()])
    ax.set_title(f"Domain: {domain.name}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_original_recon_error_panel(path: Path, true: np.ndarray, pred: np.ndarray, domain: DomainSpec, time: float, title: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    err = pred - true
    vmin = np.nanpercentile(true, 2)
    vmax = np.nanpercentile(true, 98)
    emax = np.nanpercentile(np.abs(err), 98)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, arr, name in zip(axes, [true, pred, err], ["Original", "Reconstructed", "Error"]):
        if name == "Error":
            im = ax.imshow(arr, origin="lower", vmin=-emax, vmax=emax)
        else:
            im = ax.imshow(arr, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"{title} t={time:.4g}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_animation(path: Path, true_seq: np.ndarray, pred_seq: np.ndarray, domain: DomainSpec, times: np.ndarray, title: str = "", fps: int = 8) -> None:
    try:
        import imageio.v2 as imageio
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("imageio is required only when animation output is enabled") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    # Limit long sequences for report size while preserving temporal overview.
    T = len(times)
    idxs = np.linspace(0, T - 1, min(T, 80)).round().astype(int)
    tmp_dir = path.parent / f".{path.stem}_frames"
    tmp_dir.mkdir(exist_ok=True)
    try:
        for j, i in enumerate(idxs):
            frame_path = tmp_dir / f"frame_{j:04d}.png"
            save_original_recon_error_panel(frame_path, true_seq[i], pred_seq[i], domain, float(times[i]), title)
            frames.append(imageio.imread(frame_path))
        imageio.mimsave(path, frames, fps=fps)
    finally:
        for p in tmp_dir.glob("*.png"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()


def save_field_animation(
    path: Path,
    field_seq: np.ndarray,
    domain: DomainSpec,
    times: np.ndarray,
    title: str = "",
    fps: int = 8,
    max_frames: int = 80,
) -> None:
    try:
        import imageio.v2 as imageio
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("imageio is required only when animation output is enabled") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(field_seq, dtype=float)
    values = arr[:, domain.mask]
    finite_abs = np.abs(values[np.isfinite(values)])
    vmax = float(np.nanpercentile(finite_abs, 98)) if finite_abs.size else 1.0
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
    frames = []
    idxs = np.linspace(0, len(times) - 1, min(len(times), max_frames)).round().astype(int)
    tmp_dir = path.parent / f".{path.stem}_frames"
    tmp_dir.mkdir(exist_ok=True)
    try:
        for j, i in enumerate(idxs):
            frame_path = tmp_dir / f"frame_{j:04d}.png"
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            im = ax.imshow(arr[i], origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title(f"{title} t={float(times[i]):.4g}")
            ax.set_axis_off()
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.tight_layout()
            fig.savefig(frame_path, dpi=120)
            plt.close(fig)
            frames.append(imageio.imread(frame_path))
        imageio.mimsave(path, frames, fps=fps)
    finally:
        for p in tmp_dir.glob("*.png"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()


def save_line_plot(path: Path, df: pd.DataFrame, x: str, y: str, hue: str, title: str, ylabel: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, part in df.groupby(hue):
        part = part.sort_values(x)
        ax.plot(part[x], part[y], marker="o", label=str(key))
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_bar_plot(path: Path, df: pd.DataFrame, x: str, y: str, title: str, ascending: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d = df.sort_values(y, ascending=ascending)
    labels = d[x].astype(str)
    use_horizontal = len(d) > 8 or (len(labels) > 0 and labels.str.len().max() > 18)
    if use_horizontal:
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(d) + 1.5)))
        ax.barh(labels, d[y])
        ax.set_xlabel(y)
        ax.set_ylabel(x)
        ax.invert_yaxis()
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(labels, d[y])
        ax.set_ylabel(y)
        ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_scatter_plot(
    path: Path,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    title: str,
    ylabel: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if hue and hue in df:
        for key, part in df.groupby(hue):
            ax.scatter(part[x], part[y], s=28, alpha=0.8, label=str(key))
        ax.legend(fontsize=8)
    else:
        ax.scatter(df[x], df[y], s=28, alpha=0.8)
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_parity_plot(
    path: Path,
    true: np.ndarray,
    pred: np.ndarray,
    domain: DomainSpec,
    title: str,
    max_points: int = 60000,
    seed: int = 42,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(true)[:, domain.mask].ravel()
    p = np.asarray(pred)[:, domain.mask].ravel()
    valid = np.isfinite(y) & np.isfinite(p)
    y = y[valid]
    p = p[valid]
    if len(y) == 0:
        return
    if len(y) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=max_points, replace=False)
        y = y[idx]
        p = p[idx]
    diff = y - p
    mse = float(np.mean(diff**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(diff**2) / (sst + 1e-12))
    lo = float(min(np.nanmin(y), np.nanmin(p)))
    hi = float(max(np.nanmax(y), np.nanmax(p)))
    pad = 0.03 * (hi - lo if hi > lo else 1.0)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, p, s=2, alpha=0.18, linewidths=0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", linewidth=1.0, linestyle="--", label="y=x")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted / reconstructed")
    ax.set_title(title)
    ax.text(0.04, 0.96, f"R2={r2:.4f}\nMSE={mse:.4g}", transform=ax.transAxes, va="top", ha="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_html_report(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [f"<h1>{title}</h1>"]
    for heading, html in sections:
        body.append(f"<h2>{heading}</h2>\n{html}")
    path.write_text("<html><meta charset='utf-8'><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")
