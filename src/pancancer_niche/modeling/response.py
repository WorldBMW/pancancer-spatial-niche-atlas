"""免疫治疗（ICB）响应评估：响应率比较、AUC（含 bootstrap 置信区间）、
与免疫浸润/检查点/TLS 打分相关、以及相对既有标志的增量 AUC。

所有分析都是关联性描述：AUC 高只说明"评分与响应在观测上同向"，不代表预测效能可临床使用。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .survival import roc_auc


def response_by_group(labels: Sequence[int], high_group: Sequence[int]) -> Dict[str, float]:
    """高/低评分组的响应率与 Fisher 精确检验。"""
    df = pd.DataFrame({"label": np.asarray(labels, int), "group": np.asarray(high_group, int)}).dropna()
    tab = pd.crosstab(df["group"], df["label"])
    for col in (0, 1):
        if col not in tab.columns:
            tab[col] = 0
    tab = tab[[0, 1]].sort_index()
    if tab.shape[0] < 2:
        return {"n": int(len(df))}
    odds, p = stats.fisher_exact(tab.values)
    return {
        "n": int(len(df)),
        "response_rate_high": float(tab.loc[1, 1] / max(tab.loc[1].sum(), 1)),
        "response_rate_low": float(tab.loc[0, 1] / max(tab.loc[0].sum(), 1)),
        "odds_ratio": float(odds),
        "p": float(p),
    }


def predict_response(score: Sequence[float], labels: Sequence[int],
                     n_bootstrap: int = 1000, seed: int = 0) -> Dict[str, float]:
    """评分对响应的判别能力（AUC + bootstrap 95%CI + 置换 p）。"""
    s = np.asarray(score, float)
    y = np.asarray(labels, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    auc = roc_auc(y, s)
    out = {"auc": auc, "n_responders": int((y == 1).sum()), "n_nonresponders": int((y == 0).sum()),
           "auc_ci_low": np.nan, "auc_ci_high": np.nan, "p_perm": np.nan}
    if not np.isfinite(auc) or len(y) < 10:
        return out
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc(y[idx], s[idx]))
    if boots:
        out["auc_ci_low"] = float(np.quantile(boots, 0.025))
        out["auc_ci_high"] = float(np.quantile(boots, 0.975))
    null = []
    for _ in range(int(min(n_bootstrap, 500))):
        null.append(roc_auc(rng.permutation(y), s))
    null = np.asarray([v for v in null if np.isfinite(v)])
    if null.size:
        out["p_perm"] = float((1 + np.sum(null >= auc)) / (null.size + 1))
    return out


def correlate_with_immune(score: pd.Series, immune: pd.DataFrame) -> pd.DataFrame:
    """评分与免疫/基质/TLS 打分（或基因表达）的 Spearman 相关。"""
    rows = []
    for col in immune.columns:
        common = score.index.intersection(immune.index)
        if len(common) < 10:
            continue
        values = immune.loc[common, col].astype(float)
        ok = values.notna()
        if ok.sum() < 10:
            continue
        rho, p = stats.spearmanr(score.loc[common].values[ok.values], values.values[ok.values])
        rows.append({"feature": col, "spearman_rho": float(rho), "p": float(p), "n": int(ok.sum())})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    order = np.argsort(table["p"].values)
    adjusted = table["p"].values[order] * len(order) / (np.arange(len(order)) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    table.loc[table.index[order], "fdr"] = np.minimum(adjusted, 1)
    return table.sort_values("spearman_rho", ascending=False).reset_index(drop=True)


def incremental_value(score: Sequence[float], labels: Sequence[int],
                      baselines: Optional[Dict[str, Sequence[float]]] = None,
                      n_perm: int = 500, seed: int = 0) -> pd.DataFrame:
    """与既有标志（CD8/TIL 打分、IFN-γ、检查点表达等）比较响应预测的增量 AUC。

    增量的显著性用置换检验：随机打乱联合模型的权重方向，看 AUC 提升是否可复现。
    """
    labels = np.asarray(labels, int)
    score = np.asarray(score, float)
    rows = [{"model": "niche_score", "auc": roc_auc(labels, score)}]
    baselines = baselines or {}
    for name, values in baselines.items():
        rows.append({"model": name, "auc": roc_auc(labels, np.asarray(values, float))})
    if baselines:
        parts = [score] + [np.asarray(v, float) for v in baselines.values()]
        z = [(p - np.nanmean(p)) / (np.nanstd(p) + 1e-9) for p in parts]
        combined = np.nansum(z, axis=0)
        auc_combined = roc_auc(labels, combined)
        best_base = max(r["auc"] for r in rows[1:] if np.isfinite(r["auc"])) if len(rows) > 1 else np.nan
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(int(n_perm)):
            signs = rng.choice([-1.0, 1.0], size=len(parts))
            null.append(roc_auc(labels, np.nansum([s * zi for s, zi in zip(signs, z)], axis=0)))
        null = np.asarray([v for v in null if np.isfinite(v)])
        delta = auc_combined - best_base if np.isfinite(best_base) else np.nan
        p = float((1 + np.sum(null - np.nanmean(null) >= (delta - 0.0))) / (null.size + 1)) if null.size else np.nan
        rows.append({"model": "combined_equal_weight", "auc": auc_combined,
                     "delta_vs_best_baseline": delta, "delta_p": p})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def response_summary(score: pd.Series, labels: pd.Series, group_method: str = "median",
                     baselines: Optional[pd.DataFrame] = None,
                     n_bootstrap: int = 1000) -> Dict[str, float]:
    """一次给出响应分析的全部关键数字（响应率、AUC、CI、置换 p、增量）。"""
    from .signature import split_high_low

    common = score.index.intersection(labels.index)
    if len(common) < 10:
        return {"n": int(len(common))}
    s = score.loc[common].astype(float)
    y = labels.loc[common].astype(int)
    group = split_high_low(s, method=group_method)
    out = {"n": int(len(common))}
    out.update(response_by_group(y.values, group.values))
    out.update(predict_response(s.values, y.values, n_bootstrap=n_bootstrap))
    if baselines is not None and not baselines.empty:
        base_cols = [c for c in baselines.columns if c in common]
        if base_cols:
            inc = incremental_value(s.values, y.values,
                                    {c: baselines.loc[common, c].values for c in base_cols})
            row = inc[inc["model"] == "combined_equal_weight"]
            if not row.empty:
                out["auc_combined"] = float(row.iloc[0]["auc"])
                out["delta_vs_best_baseline"] = float(row.iloc[0].get("delta_vs_best_baseline", np.nan))
                out["delta_p"] = float(row.iloc[0].get("delta_p", np.nan))
    return out
