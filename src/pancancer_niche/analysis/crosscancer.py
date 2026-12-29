"""跨癌种生态位一致性判定（路线2 的核心算法）。

思路
    1. 每个样本的候选生态位用「邻域细胞状态组成向量」表示（来自 04_niche_atlas）；
    2. 把所有样本的生态位组成向量聚成跨癌种的生态位类型（niche type）；
    3. 对每个类型，用「癌种质心之间的余弦相似度」衡量跨癌种组成一致性，
       用「top 状态集合的 Jaccard」衡量组成身份是否一致；
    4. 置换检验：在每个类型内部打乱癌种标签，重算一致性统计量，得到 z 与经验 p 值，
       跨类型做 BH-FDR；
    5. 按出现癌种数、一致性、复现样本比例给出保守 vs 特异的判定表。

所有输出都是关联性描述：一致性高表示「在多个癌种中被观察到相似的空间组成」，
不代表跨癌种共享同一发生机制。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import annotation as ann


@dataclass
class CrossCancerConfig:
    n_niche_types: int = 6
    min_cancers: int = 2
    min_state_fraction: float = 0.05
    top_states: int = 5
    n_perm: int = 500
    fdr_cutoff: float = 0.1
    min_cosine_conserved: float = 0.6
    seed: int = 0


# --------------------------------------------------------------------------- 基础工具


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR；NaN 保持 NaN。"""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    values = p[ok]
    n = values.size
    order = np.argsort(values)
    ranked = values[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n)
    adjusted[order] = np.minimum(ranked, 1.0)
    out[ok] = adjusted
    return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def top_state_set(vector: Sequence[float], states: Sequence[str], top_k: int = 5,
                  min_fraction: float = 0.05) -> set:
    """取占比最高的若干状态名（低于阈值的剔除），用于 Jaccard 比较。"""
    order = np.argsort(np.asarray(vector, dtype=float))[::-1]
    picked = [str(states[i]) for i in order[:top_k] if float(vector[i]) >= min_fraction]
    if not picked and len(order):
        picked = [str(states[order[0]])]
    return set(picked)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return float(len(a & b)) / float(len(union)) if union else 0.0


# --------------------------------------------------------------------------- 组成矩阵


def prepare_state_matrix(comp_table: pd.DataFrame, state_cols: Optional[Sequence[str]] = None,
                         index_keys: Sequence[str] = ("cancer", "sample", "niche_id")) -> pd.DataFrame:
    """把长表组成整理成行归一化的组成矩阵（行=样本内生态位，列=统一细胞状态）。"""
    if comp_table.empty:
        return pd.DataFrame(columns=list(state_cols or ann.canonical_states()))
    states = list(state_cols or ann.canonical_states())
    table = comp_table.copy()
    for s in states:
        if s not in table.columns:
            table[s] = 0.0
    values = table[states].astype(float).clip(lower=0)
    total = values.sum(axis=1)
    values = values.div(total.replace(0, np.nan), axis=0).fillna(0.0)
    keys = [k for k in index_keys if k in table.columns]
    values.index = pd.MultiIndex.from_frame(table[keys]) if keys else table.index
    return values


def cluster_niche_types(state_matrix: pd.DataFrame, n_types: int = 6, seed: int = 0) -> pd.Series:
    """跨癌种生态位聚类：组成向量 → niche type 标签（NT1…NTk，按聚类中心混合度排序）。"""
    if state_matrix.empty:
        return pd.Series(dtype=object)
    k = int(max(2, min(n_types, len(state_matrix))))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(state_matrix.values)
    labels = km.labels_
    # 按簇中心的有效状态数从高到低重命名，保证编号含义稳定（NT1 最混杂）
    centers = pd.DataFrame(km.cluster_centers_, columns=state_matrix.columns)
    eff = np.array([ann.effective_state_number(row.values) for _, row in centers.iterrows()])
    order = np.argsort(eff)[::-1]
    remap = {int(old): "NT%d" % (rank + 1) for rank, old in enumerate(order)}
    return pd.Series([remap[int(l)] for l in labels], index=state_matrix.index, name="niche_type")


def cancer_labels_from_index(state_matrix: pd.DataFrame, key: str = "cancer") -> np.ndarray:
    """从 MultiIndex 里取癌种标签。"""
    if isinstance(state_matrix.index, pd.MultiIndex):
        names = list(state_matrix.index.names)
        if key in names:
            return np.asarray([str(v) for v in state_matrix.index.get_level_values(key)])
    raise KeyError("组成矩阵索引缺少 '%s' 层级" % key)


def sample_labels_from_index(state_matrix: pd.DataFrame, key: str = "sample") -> np.ndarray:
    if isinstance(state_matrix.index, pd.MultiIndex):
        names = list(state_matrix.index.names)
        if key in names:
            return np.asarray([str(v) for v in state_matrix.index.get_level_values(key)])
    return np.asarray([str(i) for i in state_matrix.index])


# --------------------------------------------------------------------------- 一致性统计量


def _cancer_centroids(rows: np.ndarray, groups: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    for g in pd.unique(groups):
        out[str(g)] = rows[groups == g].mean(axis=0)
    return out


def type_consistency(state_matrix: pd.DataFrame, types: pd.Series,
                     cancer_labels: np.ndarray, min_state_fraction: float = 0.05,
                     top_k: int = 5) -> pd.DataFrame:
    """每个生态位类型的组成一致性：癌种质心两两余弦、top 状态 Jaccard、癌种分布等。"""
    states = list(state_matrix.columns)
    rows = []
    for niche_type in pd.unique(types.values):
        mask = (types.values == niche_type)
        sub = state_matrix.values[mask]
        groups = cancer_labels[mask]
        centroids = _cancer_centroids(sub, groups)
        pairs = [(a, b) for i, a in enumerate(sorted(centroids)) for b in sorted(centroids)[i + 1:]]
        cos = [cosine(centroids[a], centroids[b]) for a, b in pairs]
        cos = [v for v in cos if np.isfinite(v)]
        jac = []
        for a, b in pairs:
            jac.append(jaccard(top_state_set(centroids[a], states, top_k, min_state_fraction),
                               top_state_set(centroids[b], states, top_k, min_state_fraction)))
        counts = pd.Series(groups).value_counts()
        overall = sub.mean(axis=0)
        rows.append({
            "niche_type": str(niche_type),
            "n_cancers": int(counts.size),
            "n_samples": int(len(set(sample_labels_from_index(state_matrix)[mask]))) if mask.any() else 0,
            "n_niches": int(mask.sum()),
            "mean_cosine": float(np.mean(cos)) if cos else np.nan,
            "min_cosine": float(np.min(cos)) if cos else np.nan,
            "mean_jaccard": float(np.mean(jac)) if jac else np.nan,
            "dominant_cancer": str(counts.index[0]),
            "dominant_cancer_fraction": float(counts.iloc[0] / counts.sum()),
            "cancer_entropy": ann.entropy(counts.values / counts.sum()),
            "top_states": ";".join(ann.top_states(pd.Series(overall, index=states), top_k, min_state_fraction)),
            "archetype": ann.match_archetype(pd.Series(overall, index=states))[0],
            "archetype_similarity": ann.match_archetype(pd.Series(overall, index=states))[1],
            "mean_effective_states": float(np.mean([ann.effective_state_number(r) for r in sub])),
        })
    return pd.DataFrame(rows).sort_values(["n_cancers", "mean_cosine"], ascending=False).reset_index(drop=True)


def permutation_test(state_matrix: pd.DataFrame, types: pd.Series, cancer_labels: np.ndarray,
                     n_perm: int = 500, seed: int = 0, null_mode: str = "rows") -> pd.DataFrame:
    """置换检验：判断某生态位类型的跨癌种组成一致性是否高于随机。

    统计量：类型内「癌种质心两两余弦相似度」的均值。

    零分布（null_mode）
        rows   在主：从全部生态位里随机抽取与该类型同样多的生态位（保留真实癌种标签），
               重算统计量。检验的是"这个类型的组成是否真的由癌种间共享结构决定"，
               而不是随便一组生态位。这是判定保守生态位的主检验。
        labels 次：在类型内部打乱癌种标签，重算统计量。检验的是"跨癌种相似度是否
               高于同一批生态位随机分组的期望"，更保守（类型内组成本就同质时功效很低），
               作为辅助列输出。

    输出：observed_cosine / null_mean / null_sd / z / p（以及 label_mode 的 z_label / p_label）。
    """
    rng = np.random.default_rng(seed)
    all_values = state_matrix.values
    all_cancers = np.asarray([str(c) for c in cancer_labels])
    rows = []
    for niche_type in pd.unique(types.values):
        mask = (types.values == niche_type)
        sub = all_values[mask]
        groups = all_cancers[mask]
        uniq = pd.unique(groups)
        if len(uniq) < 2 or len(sub) < 3:
            rows.append({"niche_type": str(niche_type), "observed_cosine": np.nan,
                         "null_mean": np.nan, "null_sd": np.nan, "z": np.nan, "p": np.nan,
                         "z_label": np.nan, "p_label": np.nan})
            continue

        def stat(values: np.ndarray, labels: np.ndarray) -> float:
            centroids = _cancer_centroids(values, labels)
            keys = sorted(centroids)
            if len(keys) < 2:
                return np.nan
            vals = [cosine(centroids[a], centroids[b])
                    for i, a in enumerate(keys) for b in keys[i + 1:]]
            return float(np.nanmean(vals))

        observed = stat(sub, groups)

        if null_mode == "rows":
            null = np.array([stat(all_values[idx], all_cancers[idx])
                             for idx in (rng.choice(len(all_values), size=len(sub), replace=False)
                                         for _ in range(int(n_perm)))])
        else:
            null = np.array([stat(sub, rng.permutation(groups)) for _ in range(int(n_perm))])
        null = null[np.isfinite(null)]

        label_null = np.array([stat(sub, rng.permutation(groups)) for _ in range(int(n_perm))])
        label_null = label_null[np.isfinite(label_null)]

        if null.size < 5 or not np.isfinite(observed):
            rows.append({"niche_type": str(niche_type), "observed_cosine": observed,
                         "null_mean": np.nan, "null_sd": np.nan, "z": np.nan, "p": np.nan,
                         "z_label": np.nan, "p_label": np.nan})
            continue
        mean = float(null.mean())
        sd = float(null.std(ddof=1)) + 1e-12
        p = float((1 + np.sum(null >= observed)) / (null.size + 1))
        # --- null-distribution quantiles + effect size with bootstrap CI (R2-1) ---
        null_median = float(np.median(null))
        null_q05 = float(np.quantile(null, 0.05))
        null_q95 = float(np.quantile(null, 0.95))
        effect = float(observed - null_median)
        B = 2000
        boot_eff = []
        n_sub = len(sub)
        for _ in range(B):
            idx = rng.integers(0, n_sub, size=n_sub)
            obs_b = stat(sub[idx], groups[idx])
            nm_b = float(np.median(rng.choice(null, size=null.size, replace=True)))
            if np.isfinite(obs_b):
                boot_eff.append(obs_b - nm_b)
        boot_eff = np.asarray(boot_eff)
        effect_ci_low = float(np.quantile(boot_eff, 0.025)) if boot_eff.size else np.nan
        effect_ci_high = float(np.quantile(boot_eff, 0.975)) if boot_eff.size else np.nan
        row = {"niche_type": str(niche_type), "observed_cosine": observed,
               "null_mean": mean, "null_sd": sd,
               "null_median": null_median, "null_q05": null_q05, "null_q95": null_q95,
               "effect": effect, "effect_ci_low": effect_ci_low, "effect_ci_high": effect_ci_high,
               "z": float((observed - mean) / sd), "p": p, "n_perm": int(null.size)}
        if label_null.size >= 5:
            lmean = float(label_null.mean())
            lsd = float(label_null.std(ddof=1)) + 1e-12
            row["z_label"] = float((observed - lmean) / lsd)
            row["p_label"] = float((1 + np.sum(label_null >= observed)) / (label_null.size + 1))
        else:
            row["z_label"], row["p_label"] = np.nan, np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table["fdr"] = bh_fdr(table["p"].values)
    return table


# --------------------------------------------------------------------------- 保守 vs 特异


def conservation_table(comp_table: pd.DataFrame, n_types: int = 6, n_perm: int = 500,
                       min_state_fraction: float = 0.05, top_states: int = 5,
                       fdr_cutoff: float = 0.1, min_cancers: int = 2,
                       min_cosine_conserved: float = 0.6, seed: int = 0,
                       state_cols: Optional[Sequence[str]] = None,
                       null_mode: str = "rows") -> Dict[str, pd.DataFrame]:
    """端到端：组成表 → 类型聚类 → 一致性 → 置换检验 → 保守/特异初判。

    返回 dict：
        state_matrix   行归一化组成矩阵
        types          生态位类型标签
        consistency    每类型的组成一致性指标
        permutation    置换检验 z / p / FDR
        table          合并后的生态位类型总表（含 conserved/specific 初判）
        by_cancer      癌种×类型 的出现比例（用于看覆盖偏向）
    """
    matrix = prepare_state_matrix(comp_table, state_cols=state_cols)
    if matrix.empty:
        empty = pd.DataFrame()
        return {"state_matrix": matrix, "types": pd.Series(dtype=object), "consistency": empty,
                "permutation": empty, "table": empty, "by_cancer": empty}
    types = cluster_niche_types(matrix, n_types=n_types, seed=seed)
    cancers = cancer_labels_from_index(matrix, "cancer")
    consistency = type_consistency(matrix, types, cancers, min_state_fraction, top_states)
    perm = permutation_test(matrix, types, cancers, n_perm=n_perm, seed=seed, null_mode=null_mode)

    table = consistency.merge(perm, on="niche_type", how="left")
    flags = []
    for _, row in table.iterrows():
        conserved = (row["n_cancers"] >= min_cancers
                     and np.isfinite(row.get("fdr", np.nan)) and row["fdr"] <= fdr_cutoff
                     and row["mean_cosine"] >= min_cosine_conserved)
        specific = (row["n_cancers"] < min_cancers) or (row["dominant_cancer_fraction"] >= 0.8)
        flags.append("conserved" if conserved else ("cancer_specific" if specific else "intermediate"))
    table["initial_class"] = flags

    by_cancer = pd.crosstab(pd.Series(cancers, name="cancer"), pd.Series(types.values, name="niche_type"),
                            normalize="index")
    return {"state_matrix": matrix, "types": types, "consistency": consistency,
            "permutation": perm, "table": table, "by_cancer": by_cancer}


def shared_state_profile(state_matrix: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    """每个生态位类型的平均状态组成（生态位类型×状态）。"""
    df = state_matrix.copy()
    df["niche_type"] = np.asarray(types.values)
    out = df.groupby("niche_type").mean()
    return out


def cancer_specific_types(by_cancer: pd.DataFrame, coverage_threshold: float = 0.02) -> pd.DataFrame:
    """在每个癌种里的出现比例表（用于说明"某类型只在个别癌种出现"）。"""
    if by_cancer.empty:
        return by_cancer
    coverage = (by_cancer >= coverage_threshold).sum(axis=0).rename("n_cancers_present")
    dominant = by_cancer.idxmax(axis=0).rename("dominant_cancer")
    peak = by_cancer.max(axis=0).rename("peak_fraction")
    return pd.concat([coverage, dominant, peak], axis=1).reset_index()


def niche_type_recurrence(state_matrix: pd.DataFrame, types: pd.Series,
                          min_fraction: float = 0.01) -> pd.DataFrame:
    """每个类型在各癌种内的样本占比与出现癌种数（复现性证据）。"""
    samples = sample_labels_from_index(state_matrix)
    cancers = cancer_labels_from_index(state_matrix)
    df = pd.DataFrame({"sample": samples, "cancer": cancers, "niche_type": types.values})
    tab = pd.crosstab(df["niche_type"], df["cancer"], normalize="columns")
    present = (tab >= min_fraction).sum(axis=1)
    out = pd.DataFrame({
        "n_cancers_present": present,
        "mean_cancer_fraction": tab.mean(axis=1),
        "max_cancer_fraction": tab.max(axis=1),
        "replicated": present >= 2,
    })
    return out.reindex(sorted(tab.index))


def compare_two_cancer_profiles(profile_a: pd.Series, profile_b: pd.Series) -> Dict[str, float]:
    """两个癌种在同一生态位类型上的组成差异（余弦 + L1 距离 + top 状态重合）。"""
    states = sorted(set(profile_a.index) | set(profile_b.index))
    va = np.array([float(profile_a.get(s, 0.0)) for s in states])
    vb = np.array([float(profile_b.get(s, 0.0)) for s in states])
    return {
        "cosine": cosine(va, vb),
        "l1_distance": float(np.abs(va - vb).sum()),
        "jaccard": jaccard(top_state_set(va, states, 5, 0.05), top_state_set(vb, states, 5, 0.05)),
    }


def integrated_rank(table: pd.DataFrame, weight_coverage: float = 0.4,
                    weight_cosine: float = 0.4, weight_z: float = 0.2) -> pd.DataFrame:
    """把出现癌种数、组成一致性、置换 z 合成一个排序分（仅用于排序，不参与统计推断）。"""
    if table.empty:
        return table
    out = table.copy()
    cov = out["n_cancers"] / max(out["n_cancers"].max(), 1)
    zmax = np.nanmax(np.abs(out["z"].values)) if np.isfinite(out["z"]).any() else 1.0
    zs = out["z"].fillna(0.0) / (zmax if zmax > 0 else 1.0)
    out["rank_score"] = (weight_coverage * cov + weight_cosine * out["mean_cosine"].fillna(0.0)
                         + weight_z * zs)
    return out.sort_values("rank_score", ascending=False).reset_index(drop=True)
