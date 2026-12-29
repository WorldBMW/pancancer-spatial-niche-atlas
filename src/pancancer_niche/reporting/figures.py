"""作图：空间生态位图、组成热图、跨癌种保守度热图、KM 曲线、森林图。

所有图以 300 dpi PNG + PDF 落盘，风格与路线1 保持一致（无缝极、小字号、无标题堆砌）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return plt


def _save(fig, out_base) -> Dict[str, str]:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    fig.savefig(str(png))
    fig.savefig(str(pdf))
    plt = _plt()
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_niche_map(spot_table: pd.DataFrame, out_base, point_size: float = 4.0,
                   niche_col: str = "niche_type", sample_col: str = "sample") -> Dict[str, str]:
    """按样本分面的空间生态位图（x/y 为空间坐标）。"""
    plt = _plt()
    samples = list(pd.unique(spot_table[sample_col]))
    n = max(len(samples), 1)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False)
    niches = sorted(pd.unique(spot_table[niche_col].astype(str)))
    cmap = plt.get_cmap("tab20")
    colors = {nid: cmap(i % 20) for i, nid in enumerate(niches)}
    for ax, sample in zip(axes.ravel(), samples):
        sub = spot_table[spot_table[sample_col] == sample]
        for nid in niches:
            pts = sub[sub[niche_col].astype(str) == nid]
            if pts.empty:
                continue
            ax.scatter(pts["x"], pts["y"], s=point_size, c=[colors[nid]], label=nid, linewidths=0)
        ax.set_title(str(sample), fontsize=7)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(samples):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[nid], label=nid) for nid in niches]
    fig.legend(handles=handles, loc="center right", fontsize=6, frameon=False)
    return _save(fig, out_base)


def plot_composition_heatmap(composition: pd.DataFrame, out_base, title: str = "",
                            ylabels: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """生态位/癌种 × 细胞状态 的组成热图。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(4.0, composition.shape[1] * 0.45),
                                    max(2.5, composition.shape[0] * 0.35)))
    im = ax.imshow(composition.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(composition.shape[1]))
    ax.set_xticklabels(composition.columns, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(composition.shape[0]))
    ax.set_yticklabels(list(ylabels) if ylabels is not None else [str(i) for i in composition.index], fontsize=6)
    ax.set_title(title, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="fraction")
    return _save(fig, out_base)


def plot_conservation_heatmap(by_cancer: pd.DataFrame, out_base,
                              title: str = "niche type share by cancer") -> Dict[str, str]:
    """癌种×生态位类型 的出现比例热图（跨癌种保守性直观检查）。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(3.5, by_cancer.shape[1] * 0.5),
                                    max(2.5, by_cancer.shape[0] * 0.35)))
    im = ax.imshow(by_cancer.values, aspect="auto", cmap="magma")
    ax.set_xticks(range(by_cancer.shape[1]))
    ax.set_xticklabels(by_cancer.columns, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(by_cancer.shape[0]))
    ax.set_yticklabels(by_cancer.index, fontsize=6)
    ax.set_title(title, fontsize=8)
    vmax = float(np.nanmax(by_cancer.values)) or 1.0
    for i in range(by_cancer.shape[0]):
        for j in range(by_cancer.shape[1]):
            val = float(by_cancer.values[i, j])
            color = "white" if val < 0.5 * vmax else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)
    fig.colorbar(im, ax=ax, shrink=0.8, label="fraction of niches")
    return _save(fig, out_base)


def plot_conservation_scores(table: pd.DataFrame, out_base,
                             score_col: str = "conservation_score",
                             label_col: str = "niche_type") -> Dict[str, str]:
    """各生态位类型的保守度评分条形图（按分类着色）。"""
    plt = _plt()
    df = table.dropna(subset=[score_col]).sort_values(score_col)
    colors = {"conserved": "#2E7D32", "cancer_specific": "#C62828", "intermediate": "#757575"}
    fig, ax = plt.subplots(figsize=(3.6, max(1.8, 0.32 * len(df) + 0.8)))
    xs = np.arange(len(df))
    palette = [colors.get(str(c), "#757575") for c in df.get("class", pd.Series(["intermediate"] * len(df)))]
    ax.barh(xs, df[score_col].values, color=palette)
    ax.set_yticks(xs)
    ax.set_yticklabels([str(v) for v in df[label_col].values], fontsize=6)
    ax.set_xlabel("conservation score")
    ax.set_xlim(0, 1)
    return _save(fig, out_base)


def plot_km(curve_df: pd.DataFrame, out_base, stats_text: str = "",
            title: str = "Kaplan-Meier by pan-cancer niche score") -> Dict[str, str]:
    """curve_df 需含 time/survival/group 三列。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for group, sub in curve_df.groupby("group"):
        ax.step(sub["time"], sub["survival"], where="post", label=str(group))
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=8)
    if stats_text:
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, ha="right", va="top", fontsize=6)
    ax.legend(frameon=False, fontsize=6)
    return _save(fig, out_base)


def plot_forest(cox_table: pd.DataFrame, out_base) -> Dict[str, str]:
    """单/多因素 Cox 森林图（HR 对数轴）。"""
    plt = _plt()
    df = cox_table.dropna(subset=["HR"]).sort_values("HR")
    fig, ax = plt.subplots(figsize=(3.4, max(2.0, 0.28 * len(df) + 1)))
    y = np.arange(len(df))
    err_low = df["HR"] - df["lower"]
    err_high = df["upper"] - df["HR"]
    ax.errorbar(df["HR"], y, xerr=[np.clip(err_low, 0, None), np.clip(err_high, 0, None)],
                fmt="o", ms=3, lw=1)
    ax.axvline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["covariate"], fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (log scale)")
    return _save(fig, out_base)


def plot_score_distribution(score: pd.Series, out_base, group: Optional[pd.Series] = None,
                            xlabel: str = "niche score") -> Dict[str, str]:
    """评分分布直方图（可分组）。"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    if group is None:
        ax.hist(score.dropna().values, bins=30, color="#4C72B0")
    else:
        df = pd.DataFrame({"score": score, "group": group}).dropna()
        for g, sub in df.groupby("group"):
            ax.hist(sub["score"].values, bins=25, alpha=0.6, label=str(g))
        ax.legend(frameon=False, fontsize=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    return _save(fig, out_base)


def plot_cancer_coverage(coverage: pd.DataFrame, out_base,
                         title: str = "cells / niches per cancer") -> Dict[str, str]:
    """各癌种数据量条形图（透明报告样本量）。"""
    plt = _plt()
    df = coverage.sort_values("n", ascending=True)
    fig, ax = plt.subplots(figsize=(3.4, max(2.0, 0.28 * len(df) + 0.8)))
    ax.barh(np.arange(len(df)), df["n"].values, color="#4C72B0")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["cancer"].values, fontsize=6)
    ax.set_xlabel("n")
    ax.set_title(title, fontsize=8)
    return _save(fig, out_base)


def plot_lr_axis_comparison(table: pd.DataFrame, out_base, value_col: str = "mean_log2_ratio",
                            label_col: str = "axis", top_n: int = 20) -> Dict[str, str]:
    """跨癌种配受体轴富集比较条形图。"""
    plt = _plt()
    df = table.dropna(subset=[value_col]).sort_values(value_col).tail(top_n)
    fig, ax = plt.subplots(figsize=(3.6, max(2.0, 0.28 * len(df) + 0.8)))
    ax.barh(np.arange(len(df)), df[value_col].values,
            color=["#C62828" if v > 0 else "#1565C0" for v in df[value_col].values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df[label_col].values, fontsize=6)
    ax.set_xlabel("mean log2 ratio (inside / outside)")
    return _save(fig, out_base)


def plot_icb_auc_forest(summary: pd.DataFrame, out_base,
                        cohort_col: str = "cohort", auc_col: str = "auc",
                        ci_low_col: str = "auc_ci_low", ci_high_col: str = "auc_ci_high",
                        n_col: str = "n", ref: float = 0.5) -> Dict[str, str]:
    """ICB 队列响应预测 AUC 森林图（95% CI + 0.5 参考线 + 样本量标注）。"""
    plt = _plt()
    df = summary.dropna(subset=[auc_col]).copy().sort_values(auc_col, ascending=True)
    fig, ax = plt.subplots(figsize=(4.2, max(1.8, 0.42 * len(df) + 0.8)))
    y = np.arange(len(df))
    err_low = (df[auc_col] - df[ci_low_col]).clip(lower=0).values
    err_high = (df[ci_high_col] - df[auc_col]).clip(lower=0).values
    ax.errorbar(df[auc_col].values, y, xerr=[err_low, err_high],
                fmt="o", ms=4, lw=1.2, color="#1565C0", capsize=2.5, capthick=1)
    ax.axvline(ref, color="grey", ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df[cohort_col].astype(str).values, fontsize=7)
    ax.set_xlabel("AUC (response prediction)")
    lo = max(0.0, float(df[ci_low_col].min()) - 0.06)
    hi = min(1.02, float(df[ci_high_col].max()) + 0.18)
    ax.set_xlim(lo, hi)
    for i, (_, r) in enumerate(df.iterrows()):
        n_txt = f"n={int(r[n_col])}" if n_col in r and pd.notna(r.get(n_col)) else ""
        ax.text(r[ci_high_col] + 0.02, i, n_txt, va="center", fontsize=6, color="#333")
    return _save(fig, out_base)


def plot_icb_response_rate(summary: pd.DataFrame, out_base,
                           cohort_col: str = "cohort",
                           high_col: str = "response_rate_high",
                           low_col: str = "response_rate_low",
                           p_col: str = "p") -> Dict[str, str]:
    """ICB 队列高/低生态位评分分组的响应率对比条形图（附 Fisher p）。"""
    plt = _plt()
    df = summary.dropna(subset=[high_col, low_col]).copy()
    fig, ax = plt.subplots(figsize=(max(3.4, 0.95 * len(df) + 1.4), 3.0))
    x = np.arange(len(df))
    w = 0.36
    ax.bar(x - w / 2, df[high_col].values, w, color="#C62828", label="high score")
    ax.bar(x + w / 2, df[low_col].values, w, color="#1565C0", label="low score")
    ax.set_xticks(x)
    ax.set_xticklabels(df[cohort_col].astype(str).values, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("response rate")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    for i, (_, r) in enumerate(df.iterrows()):
        top = max(r[high_col], r[low_col])
        pval = r.get(p_col, np.nan)
        txt = f"p={pval:.2g}" if pd.notna(pval) else ""
        ax.text(x[i], top + 0.04, txt, ha="center", fontsize=5.5, color="#333")
    return _save(fig, out_base)
