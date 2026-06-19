from __future__ import annotations

import html
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("runs/cylinder_flow_u_star_full")
REPORT_DIR = ROOT / "overall_report"
R2_DIR = REPORT_DIR / "r2_mse_plots"
MODE_DIR = REPORT_DIR / "mode_diagnostics"
OUT_DIR = REPORT_DIR / "interpretation"


def _rel(path: Path, base: Path = OUT_DIR) -> str:
    return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def _save_decomp_learning_gap(decomp: pd.DataFrame, learning: pd.DataFrame) -> str:
    best_learning = learning.loc[learning.groupby("decomposer")["test_rel_l2_mean"].idxmin()].copy()
    rows = []
    for _, drow in decomp.iterrows():
        case = str(drow["case"])
        rows.append({"case": case, "stage": "decomposition", "rel_l2": float(drow["test_rel_l2_mean"])})
        part = best_learning[best_learning["decomposer"] == case]
        if not part.empty:
            rows.append({"case": case, "stage": "best learning", "rel_l2": float(part.iloc[0]["test_rel_l2_mean"])})
    df = pd.DataFrame(rows)
    cases = list(dict.fromkeys(df["case"].tolist()))
    y = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(cases) + 1.5)))
    width = 0.34
    for offset, stage in [(-width / 2, "decomposition"), (width / 2, "best learning")]:
        vals = []
        for case in cases:
            part = df[(df["case"] == case) & (df["stage"] == stage)]
            vals.append(float(part.iloc[0]["rel_l2"]) if not part.empty else np.nan)
        ax.barh(y + offset, vals, height=width, label=stage)
    ax.set_yticks(y)
    ax.set_yticklabels(cases)
    ax.set_xscale("log")
    ax.set_xlabel("test rel_l2 lower is better")
    ax.set_title("Reconstruction error vs learned-field error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "decomp_vs_learning_rel_l2.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _save_learning_heatmap(learning: pd.DataFrame) -> str:
    table = learning.pivot_table(index="decomposer", columns="model", values="test_rel_l2_mean", aggfunc="min")
    table = table.loc[table.min(axis=1).sort_values().index, table.min(axis=0).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.55 * len(table) + 1.8)))
    data = table.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="viridis_r", aspect="auto")
    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels(table.index)
    ax.set_title("Learning model x decomposer rel_l2")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if data[i, j] > np.nanmedian(data) else "black")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("test rel_l2")
    fig.tight_layout()
    name = "learning_model_decomposer_heatmap.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _save_dmd_variant_comparison(learning: pd.DataFrame) -> str | None:
    dmd = learning[learning["decomposer"].astype(str).str.contains("dmd", case=False, na=False)].copy()
    if dmd.empty:
        return None
    dmd = dmd.sort_values("test_rel_l2_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.35 * len(dmd) + 1.5)))
    ax.barh(dmd["pipeline"].astype(str), dmd["test_rel_l2_mean"])
    ax.set_xscale("log")
    ax.set_xlabel("test rel_l2 lower is better")
    ax.set_ylabel("DMD mode-set variant")
    ax.set_title("DMD mode-set variants")
    ax.invert_yaxis()
    fig.tight_layout()
    name = "dmd_variant_rel_l2.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _save_best_learning_by_re(samples: pd.DataFrame, learning: pd.DataFrame) -> str:
    best = learning.loc[learning.groupby("decomposer")["test_rel_l2_mean"].idxmin()]
    best_pipelines = set(best["pipeline"].astype(str))
    df = samples[samples["pipeline"].astype(str).isin(best_pipelines)].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for pipeline, part in df.groupby("pipeline"):
        part = part.sort_values("Re_case")
        ax.plot(part["Re_case"], part["rel_l2"], marker="o", linewidth=1.2, label=str(pipeline))
    ax.set_xlabel("Re_case")
    ax.set_ylabel("field rel_l2 lower is better")
    ax.set_yscale("log")
    ax.set_title("Best learning error vs Re")
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "best_learning_rel_l2_vs_re.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _mode_energy_table(mode_summary: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    rows = []
    for case, part in mode_summary.groupby("case"):
        by_index = part.sort_values("mode_index")
        by_energy = part.sort_values("energy_fraction", ascending=False)
        first_energy = float(by_index.head(top_n)["energy_fraction"].sum())
        top_energy = float(by_energy.head(top_n)["energy_fraction"].sum())
        top_modes = ", ".join(str(int(v)) for v in by_energy.head(top_n)["mode_index"])
        rows.append({
            "case": case,
            f"first_{top_n}_energy": first_energy,
            f"top_{top_n}_energy": top_energy,
            "top_modes": top_modes,
        })
    return pd.DataFrame(rows).sort_values(f"top_{top_n}_energy", ascending=False)


def _save_first_vs_top_modes(mode_table: pd.DataFrame, top_n: int = 5) -> str:
    cases = mode_table["case"].tolist()
    y = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.45 * len(cases) + 1.5)))
    width = 0.34
    ax.barh(y - width / 2, mode_table[f"first_{top_n}_energy"], height=width, label=f"first {top_n}")
    ax.barh(y + width / 2, mode_table[f"top_{top_n}_energy"], height=width, label=f"top {top_n}")
    ax.set_yticks(y)
    ax.set_yticklabels(cases)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("coefficient energy fraction")
    ax.set_title(f"First {top_n} modes vs top {top_n} contribution modes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "first_vs_top_mode_energy.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _save_topk_mode_cumulative(mode_summary: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for case, part in mode_summary.groupby("case"):
        top = part.sort_values("energy_fraction", ascending=False).reset_index(drop=True)
        top["k"] = np.arange(1, len(top) + 1)
        top["cum_energy"] = top["energy_fraction"].cumsum().clip(upper=1.0)
        ax.plot(top["k"].head(20), top["cum_energy"].head(20), marker="o", label=str(case))
    ax.set_xlim(1, 20)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("top-k modes by coefficient energy")
    ax.set_ylabel("cumulative coefficient energy")
    ax.set_title("How compact is each modal representation?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "topk_mode_energy_cumulative.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _save_decomp_mode_error(mode_k: pd.DataFrame) -> str:
    plot_df = mode_k.groupby(["case", "k"], as_index=False)["rel_l2"].mean()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for case, part in plot_df.groupby("case"):
        part = part.sort_values("k")
        ax.plot(part["k"], part["rel_l2"], marker="o", label=str(case))
    ax.set_xlabel("prefix mode count k")
    ax.set_ylabel("reconstruction rel_l2 lower is better")
    ax.set_yscale("log")
    ax.set_title("Mode count vs reconstruction error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "mode_count_vs_rel_l2_log.png"
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


def _image(name: str, caption: str) -> str:
    return (
        "<figure style='display:inline-block;vertical-align:top;width:48%;min-width:390px;margin:8px'>"
        f"<img src='{html.escape(name)}' style='width:100%;border:1px solid #ddd'>"
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def _link(path: Path, label: str) -> str:
    return f"<a href='{html.escape(_rel(path))}'>{html.escape(label)}</a>"


def _update_main_report(report_path: Path) -> None:
    if not report_path.exists():
        return
    text = report_path.read_text(encoding="utf-8")
    marker = "interpretation/interpretation_report.html"
    if marker in text:
        return
    insert = (
        "<h2>Interpretation Summary</h2>"
        "<p>考察用に整理した要約レポート: "
        "<a href='interpretation/interpretation_report.html'>interpretation_report.html</a></p>"
    )
    text = text.replace("<h2>Dataset Split</h2>", insert + "\n<h2>Dataset Split</h2>", 1)
    report_path.write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decomp = pd.read_csv(R2_DIR / "decomp_r2_mse_leaderboard.csv")
    learning = pd.read_csv(R2_DIR / "learning_r2_mse_leaderboard.csv")
    learning_samples = pd.read_csv(R2_DIR / "learning_sample_r2_mse.csv")
    mode_summary = pd.read_csv(MODE_DIR / "mode_weight_summary.csv")
    mode_k = pd.read_csv(R2_DIR / "decomp_metrics_by_k_r2_mse.csv")

    mode_table = _mode_energy_table(mode_summary)
    slim_decomp = decomp[["case", "test_rel_l2_mean", "test_mse_mean", "test_r2_mean"]].copy()
    best_learning = learning.loc[learning.groupby("decomposer")["test_rel_l2_mean"].idxmin()].copy()
    slim_learning = best_learning[["decomposer", "model", "test_rel_l2_mean", "test_mse_mean", "test_r2_mean"]].sort_values("test_rel_l2_mean")

    figures = [
        (_save_decomp_learning_gap(decomp, learning), "分解としての再構成誤差と、係数学習後の場誤差の差。学習でどれだけ悪化するかを見る図。"),
        (_save_learning_heatmap(learning), "分解手法と学習モデルの組み合わせ別誤差。モデル選択の相性を見る図。"),
        (_save_best_learning_by_re(learning_samples, learning), "Re方向の外挿・補間で誤差が偏っていないかを見る図。R2よりrel_l2のほうが差が見える。"),
        (_save_decomp_mode_error(mode_k), "prefix kでの再構成誤差。R2飽和より差が見えやすい。"),
        (_save_first_vs_top_modes(mode_table), "先頭5モードと寄与上位5モードの違い。DMDのように重要モードが後ろにある手法の判断用。"),
        (_save_topk_mode_cumulative(mode_summary), "寄与上位kモードでどれだけ係数エネルギーを説明できるか。表現のコンパクトさを見る図。"),
    ]
    dmd_variant = _save_dmd_variant_comparison(learning)
    if dmd_variant:
        figures.insert(2, (dmd_variant, "DMDのprefix mode setとfield_greedy mode setの比較。係数の大きさではなく、field再構成で有効なモード集合を確認する図。"))

    notes = """
    <p><b>読み方を整理しました。</b> R2は上位POD系でほぼ1に張り付くため、手法差の比較にはrel_l2/MSEを主に使います。</p>
    <p>分解の良さと学習後の良さは別です。分解再構成が良くても、係数が条件・時間から学習しにくい場合は実用精度が落ちます。</p>
    <p>DMDや固定基底では、モード番号順が重要度順とは限りません。先頭kだけで判断せず、prefix mode setとfield_greedy mode setを分けて見ます。</p>
    """
    sections = [
        "<h1>Cylinder Flow u_star Interpretation Report</h1>",
        "<h2>How To Read</h2>",
        notes,
        "<h2>Decision Graphs</h2>",
        "\n".join(_image(name, caption) for name, caption in figures),
        "<h2>Compact Tables</h2>",
        "<h3>Decomposition</h3>",
        slim_decomp.to_html(index=False),
        "<h3>Best Learning Per Decomposer</h3>",
        slim_learning.to_html(index=False),
        "<h3>Mode Contribution Summary</h3>",
        mode_table.to_html(index=False),
        "<h2>Detailed Reports</h2>",
        "<ul>"
        f"<li>{_link(R2_DIR / 'r2_mse_report.html', 'R2/MSE detail report')}</li>"
        f"<li>{_link(MODE_DIR / 'mode_diagnostics_report.html', 'Mode diagnostics detail report')}</li>"
        "</ul>",
    ]
    report_path = OUT_DIR / "interpretation_report.html"
    report_path.write_text("<html><meta charset='utf-8'><body>" + "\n".join(sections) + "</body></html>", encoding="utf-8")
    _update_main_report(REPORT_DIR / "cylinder_flow_u_star_full_report.html")
    print(f"Wrote interpretation report to {report_path}")


if __name__ == "__main__":
    main()
