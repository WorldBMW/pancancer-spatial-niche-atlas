"""泛癌生态位评分：特征筛选、评分公式（落盘 JSON）、高低分组。

评分公式（落盘为 JSON，便于在任意外部队列复算）::

    score_i = Σ_j coef_j * z_j(i) / Σ_j |coef_j|

其中 z_j 为基因 j 在**该队列内**的 z 分数；外部队列按自身分布标准化后套用同一系数，
因此不同队列之间可比较相对高低分组，但绝对值不可跨平台直接比较。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


def filter_features(expr: pd.DataFrame, candidates: Iterable[str],
                    min_expr: float = 0.1, max_missing: float = 0.2,
                    min_std: float = 0.05) -> List[str]:
    """在 bulk 队列中筛选可用特征基因：表达量、缺失率、方差三重过滤。"""
    keep: List[str] = []
    n = max(expr.shape[1], 1)
    for gene in dict.fromkeys(str(g) for g in candidates):
        if gene not in expr.index:
            continue
        series = pd.Series(np.asarray(expr.loc[gene], dtype=float).ravel())
        if series.isna().sum() / n > max_missing:
            continue
        if series.mean() < min_expr or series.std() < min_std:
            continue
        keep.append(gene)
    return keep


def zscore_within(expr: pd.DataFrame, genes: Sequence[str]) -> pd.DataFrame:
    """队列内按基因 z 标准化（跨队列套用同一系数前必须做）。"""
    present = [g for g in genes if g in expr.index]
    if not present:
        raise ValueError("队列中缺少全部评分基因")
    sub = expr.loc[present].astype(float)
    sd = sub.std(axis=1).replace(0, np.nan)
    return sub.sub(sub.mean(axis=1), axis=0).div(sd, axis=0)


def fit_score(expr: pd.DataFrame, coefs: Dict[str, float]) -> pd.Series:
    """按系数加权求和，返回每个样本的生态位评分。"""
    genes = [g for g in coefs if g in expr.index]
    if not genes:
        raise ValueError("队列中缺少全部评分基因，无法计算（请检查基因命名）")
    z = zscore_within(expr, genes).fillna(0.0)
    weights = np.array([float(coefs[g]) for g in genes])
    denom = np.abs(weights).sum()
    score = (z.values * weights[:, None]).sum(axis=0) / (denom if denom > 0 else 1.0)
    return pd.Series(score, index=expr.columns, name="niche_score")


def score_formula(coefs: Dict[str, float]) -> str:
    """把系数表写成可读公式，便于正文/附录直接引用。"""
    if not coefs:
        return "score = 0"
    parts = ["%+.4f*z(%s)" % (float(v), k) for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))]
    return "score = (%s) / %.4f" % (" ".join(parts), sum(abs(float(v)) for v in coefs.values()))


def save_model(path, coefs: Dict[str, float], meta: Optional[Dict] = None) -> Path:
    """保存评分模型：系数 + 公式 + 元信息（训练队列、惩罚参数、筛选来源）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "coefs": {str(k): float(v) for k, v in coefs.items()},
        "formula": score_formula(coefs),
        "meta": meta or {},
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_model(path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_high_low(score: pd.Series, method: str = "median",
                   cutoff: Optional[float] = None) -> pd.Series:
    """按中位数/上四分位/自定义截断值分组，返回 1=高 0=低。"""
    if cutoff is None:
        if method == "median":
            cutoff = float(np.nanmedian(score.values))
        elif method in ("tertile", "upper_tertile"):
            cutoff = float(np.nanquantile(score.values, 2.0 / 3.0))
        elif method == "quartile":
            cutoff = float(np.nanquantile(score.values, 0.75))
        else:
            cutoff = float(np.nanmedian(score.values))
    return (score >= cutoff).astype(int).rename("high_group")


def align_coefs(coefs: Dict[str, float], expr: pd.DataFrame) -> Dict[str, float]:
    """把模型系数对齐到某队列实际可用的基因（缺失基因直接剔除，不做补零）。"""
    return {g: float(v) for g, v in coefs.items() if g in expr.index}


def score_matrix_by_cancer(expr: pd.DataFrame, coefs: Dict[str, float],
                          cohort: pd.Series) -> pd.DataFrame:
    """按癌种分别算分（各癌种内部标准化），用于跨癌种比较相对高低。"""
    rows = []
    for cancer, samples in cohort.groupby(cohort):
        idx = [s for s in samples.index if s in expr.columns]
        if len(idx) < 5:
            continue
        try:
            score = fit_score(expr[idx], coefs)
        except ValueError:
            continue
        rows.append(pd.DataFrame({"sample": score.index, "cancer": cancer, "niche_score": score.values}))
    if not rows:
        return pd.DataFrame(columns=["sample", "cancer", "niche_score"])
    return pd.concat(rows, ignore_index=True)


def combine_scores(scores: Dict[str, pd.Series]) -> pd.Series:
    """多评分等权合并（z 分数平均），用于"联合模型"对照。"""
    frames = []
    for name, series in scores.items():
        z = (series - series.mean()) / (series.std(ddof=0) or 1.0)
        frames.append(z.rename(name))
    if not frames:
        return pd.Series(dtype=float)
    return pd.concat(frames, axis=1).mean(axis=1).rename("combined_score")
