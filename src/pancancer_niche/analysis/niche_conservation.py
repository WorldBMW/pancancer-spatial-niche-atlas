"""生态位保守度评分与癌种特异判定。

保守度评分（0–1，权重来自 configs/params.yaml 的 conservation.weights）
    conservation = w1 * 癌种覆盖度 + w2 * 组成相似度 + w3 * 样本复现比例

其中
    癌种覆盖度   = 出现癌种数 / 参与比较的癌种总数
    组成相似度   = 跨癌种组成质心两两余弦均值（来自 crosscancer.type_consistency）
    样本复现比例 = 该类型在所属癌种内出现的样本比例均值（来自 04 的样本级出现表）

特异度评分（0–1）
    specificity = 0.6 * (1 - 癌种覆盖度) + 0.4 * 主导癌种占比

判定规则（阈值全部来自 params.yaml，不在代码里硬编码）
    conservation >= conserved_score_cutoff                        → conserved（跨癌种保守）
    specificity  >= specific_score_cutoff 且 覆盖度 <= max_specific_coverage → cancer_specific（癌种特异）
    其余                                                        → intermediate
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .crosscancer import bh_fdr

DEFAULT_WEIGHTS = {"cancer_coverage": 0.4, "composition_similarity": 0.4, "sample_replication": 0.2}


def _normalized_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    weights = dict(weights or DEFAULT_WEIGHTS)
    total = sum(v for v in weights.values() if v)
    if total <= 0:
        return {k: 1.0 / len(weights) for k in weights}
    return {k: float(v) / total for k, v in weights.items()}


def conservation_score(n_cancers: int, n_total_cancers: int, mean_cosine: float,
                       sample_replication: float = 1.0,
                       weights: Optional[Dict[str, float]] = None) -> float:
    """保守度评分（0–1）。输入缺失时按 0 处理，保证可批量计算。"""
    w = _normalized_weights(weights)
    coverage = float(n_cancers) / float(n_total_cancers) if n_total_cancers else 0.0
    cosine = float(mean_cosine) if mean_cosine is not None and np.isfinite(mean_cosine) else 0.0
    replication = float(sample_replication) if sample_replication is not None and np.isfinite(sample_replication) else 0.0
    return float(w.get("cancer_coverage", 0.0) * min(coverage, 1.0)
                 + w.get("composition_similarity", 0.0) * max(min(cosine, 1.0), 0.0)
                 + w.get("sample_replication", 0.0) * max(min(replication, 1.0), 0.0))


def specificity_score(n_cancers: int, n_total_cancers: int, dominant_cancer_fraction: float,
                      coverage_weight: float = 0.6) -> float:
    """特异度评分（0–1）：癌种覆盖越窄、主导癌种占比越高，越接近 1。"""
    coverage = float(n_cancers) / float(n_total_cancers) if n_total_cancers else 0.0
    dominant = float(dominant_cancer_fraction) if np.isfinite(dominant_cancer_fraction) else 0.0
    return float(coverage_weight * (1.0 - min(coverage, 1.0)) + (1.0 - coverage_weight) * min(dominant, 1.0))


def replication_fraction(sample_membership: pd.DataFrame, niche_type: str,
                         min_fraction: float = 0.01) -> float:
    """某生态位类型在样本中的出现比例均值。

    sample_membership: 行=样本，列=生态位类型，值=该样本内该类型的占比。
    """
    if sample_membership.empty or niche_type not in sample_membership.columns:
        return 0.0
    values = sample_membership[niche_type].astype(float)
    return float((values >= min_fraction).mean())


def bootstrap_ci(values: Sequence[float], n_boot: int = 500, alpha: float = 0.05,
                 seed: int = 0, stat=np.mean) -> Tuple[float, float, float]:
    """均值的 bootstrap 置信区间（返回 点估计, 下界, 上界）。"""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(arr, size=arr.size, replace=True)) for _ in range(int(n_boot))]
    point = float(stat(arr))
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def classify(table: pd.DataFrame, n_total_cancers: int,
             weights: Optional[Dict[str, float]] = None,
             sample_membership: Optional[pd.DataFrame] = None,
             conserved_cutoff: float = 0.6, specific_cutoff: float = 0.6,
             max_specific_coverage: float = 0.25,
             fdr_cutoff: float = 0.1) -> pd.DataFrame:
    """对生态位类型总表补充保守度/特异度评分与最终分类。

    需要 table 至少包含：niche_type, n_cancers, mean_cosine, dominant_cancer_fraction；
    可选列：fdr, z（来自 crosscancer.permutation_test）。
    """
    if table.empty:
        return table
    out = table.copy()
    cons, spec, classes = [], [], []
    for _, row in out.iterrows():
        repl = 1.0
        if sample_membership is not None and not sample_membership.empty:
            repl = replication_fraction(sample_membership, str(row["niche_type"]))
        c = conservation_score(int(row["n_cancers"]), n_total_cancers, float(row.get("mean_cosine", np.nan)),
                              repl, weights)
        s = specificity_score(int(row["n_cancers"]), n_total_cancers,
                              float(row.get("dominant_cancer_fraction", np.nan)))
        cons.append(c)
        spec.append(s)
        coverage = float(row["n_cancers"]) / float(n_total_cancers) if n_total_cancers else 0.0
        fdr = row.get("fdr", np.nan)
        fdr_ok = (not np.isfinite(fdr)) or (fdr <= fdr_cutoff)
        if c >= conserved_cutoff and fdr_ok:
            classes.append("conserved")
        elif s >= specific_cutoff and coverage <= max_specific_coverage:
            classes.append("cancer_specific")
        else:
            classes.append("intermediate")
    out["conservation_score"] = cons
    out["specificity_score"] = spec
    out["class"] = classes
    out["coverage_fraction"] = out["n_cancers"] / float(n_total_cancers or 1)
    return out.sort_values(["class", "conservation_score"], ascending=[True, False]).reset_index(drop=True)


def conserved_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "class" not in table.columns:
        return pd.DataFrame()
    return table[table["class"] == "conserved"].sort_values("conservation_score", ascending=False).reset_index(drop=True)


def specific_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "class" not in table.columns:
        return pd.DataFrame()
    return table[table["class"] == "cancer_specific"].sort_values("specificity_score", ascending=False).reset_index(drop=True)


def conservation_ranking(table: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """按保守度排序的前若干类型（正文列表用）。"""
    if table.empty:
        return table
    cols = [c for c in ("niche_type", "archetype", "n_cancers", "coverage_fraction", "mean_cosine",
                        "mean_jaccard", "z", "fdr", "conservation_score", "class", "top_states")
            if c in table.columns]
    return table.sort_values("conservation_score", ascending=False)[cols].head(top_n).reset_index(drop=True)


def replication_summary(state_matrix: pd.DataFrame, types: pd.Series,
                        cancer_labels: np.ndarray, sample_labels: np.ndarray) -> pd.DataFrame:
    """类型×癌种 的样本出现比例矩阵（置信度证据：同一癌种内是否多例复现）。"""
    df = pd.DataFrame({"sample": sample_labels, "cancer": cancer_labels, "niche_type": types.values})
    per_sample = pd.crosstab(df["sample"], df["niche_type"], normalize="index")
    cancer_of_sample = df.drop_duplicates("sample").set_index("sample")["cancer"]
    rows = []
    for niche_type in per_sample.columns:
        series = per_sample[niche_type]
        for cancer in sorted(cancer_of_sample.unique()):
            samples = cancer_of_sample[cancer_of_sample == cancer].index
            sub = series.reindex(samples).dropna()
            if sub.empty:
                continue
            rows.append({
                "niche_type": niche_type, "cancer": cancer,
                "n_samples": int(sub.size),
                "n_present": int((sub >= 0.01).sum()),
                "present_fraction": float((sub >= 0.01).mean()),
                "mean_fraction": float(sub.mean()),
            })
    return pd.DataFrame(rows)


def differential_conservation(table: pd.DataFrame, cancer_column_present: bool = True) -> pd.DataFrame:
    """保守度在癌种间的差异检验（用主导癌种占比做单样本比例的卡方近似）。

    输入需要 n_cancers 与 dominant_cancer_fraction；输出每个类型的偏倚 z 与双侧 p。
    """
    from scipy import stats

    if table.empty:
        return table
    out = table.copy()
    pvals = []
    for _, row in out.iterrows():
        n = max(int(row.get("n_niches", 1)), 1)
        frac = float(row.get("dominant_cancer_fraction", 0.5))
        expected = 1.0 / max(int(row.get("n_cancers", 1)), 1)
        if n < 2:
            pvals.append(np.nan)
            continue
        z = (frac - expected) / np.sqrt(max(expected * (1 - expected) / n, 1e-12))
        pvals.append(float(2 * stats.norm.sf(abs(z))))
    out["bias_p"] = pvals
    out["bias_fdr"] = bh_fdr(out["bias_p"].values)
    return out


def summarize_classes(table: pd.DataFrame) -> Dict[str, int]:
    """分类计数，便于写进 run json。"""
    if table.empty or "class" not in table.columns:
        return {}
    return {str(k): int(v) for k, v in table["class"].value_counts().items()}


def select_focal_niche(table: pd.DataFrame) -> Optional[str]:
    """选出一个焦点生态位（保守度最高的 conserved 类型；没有则取保守度最高者）。"""
    if table.empty:
        return None
    cons = conserved_table(table)
    if not cons.empty:
        return str(cons.iloc[0]["niche_type"])
    return str(table.sort_values("conservation_score", ascending=False).iloc[0]["niche_type"])


def conservation_delta(table_a: pd.DataFrame, table_b: pd.DataFrame,
                       key: str = "niche_type") -> pd.DataFrame:
    """两组生态位类型（如 TNBC 与其他癌种）保守度对比表。"""
    if table_a.empty or table_b.empty:
        return pd.DataFrame()
    a = table_a.set_index(key)["conservation_score"].rename("score_a")
    b = table_b.set_index(key)["conservation_score"].rename("score_b")
    out = pd.concat([a, b], axis=1).dropna()
    out["delta"] = out["score_a"] - out["score_b"]
    return out.sort_values("delta", ascending=False).reset_index()
