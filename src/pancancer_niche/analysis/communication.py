"""跨癌种配受体轴比较（CellChat 风格的轻量可复现实现）。

说明
    完整 CellChat / NicheNet 需要 R 或大规模先验网络；这里用**精选先验配受体对**（32 对，
    覆盖髓系抑制、CAF-T 细胞、TLS、血管生成、检查点等泛癌常见轴）做定量比较：
        信号强度 = 配体在来源状态的平均表达 × 受体在靶状态的平均表达（几何平均抑制极端值）
    生态位内 vs 生态位外的差异用标签置换检验判定；跨癌种差异用癌种标签置换检验判定。
    结论只代表表达层面的空间共现与富集，不等于功能验证。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .crosscancer import bh_fdr

# 精选配受体轴：source_states / target_states 使用统一状态名（annotation.STATE_SIGNATURES）
LR_AXES: List[Dict[str, object]] = [
    {"axis": "SPP1_CD44", "ligand": "SPP1", "receptor": "CD44", "category": "myeloid_to_tumor",
     "source": ["Myeloid_SPP1", "Fibro_ECM"], "target": ["Malignant", "Epithelial_Normal"]},
    {"axis": "SPP1_ITGAV", "ligand": "SPP1", "receptor": "ITGAV", "category": "myeloid_to_tumor",
     "source": ["Myeloid_SPP1"], "target": ["Malignant", "Fibro_ECM"]},
    {"axis": "APOE_TREM2", "ligand": "APOE", "receptor": "TREM2", "category": "myeloid_myeloid",
     "source": ["Myeloid_SPP1"], "target": ["Myeloid_SPP1"]},
    {"axis": "TGFB1_TGFBR1", "ligand": "TGFB1", "receptor": "TGFBR1", "category": "caf_to_t",
     "source": ["Fibro_Myo", "Fibro_ECM"], "target": ["CD8_T", "CD8_Exhausted", "Treg"]},
    {"axis": "TGFB1_TGFBR2", "ligand": "TGFB1", "receptor": "TGFBR2", "category": "caf_to_t",
     "source": ["Fibro_Myo", "Fibro_ECM"], "target": ["CD8_T", "CD8_Exhausted"]},
    {"axis": "CXCL12_CXCR4", "ligand": "CXCL12", "receptor": "CXCR4", "category": "caf_to_t",
     "source": ["Fibro_Inflam", "Fibro_ECM"], "target": ["CD8_T", "CD8_Exhausted", "Treg"]},
    {"axis": "CXCL13_CXCR5", "ligand": "CXCL13", "receptor": "CXCR5", "category": "t_to_b",
     "source": ["CD8_Exhausted", "CD4_T"], "target": ["B_Plasma"]},
    {"axis": "CCL19_CCR7", "ligand": "CCL19", "receptor": "CCR7", "category": "stroma_to_t",
     "source": ["Fibro_Inflam", "Myeloid_APC"], "target": ["CD4_T", "CD8_T"]},
    {"axis": "CCL21_CCR7", "ligand": "CCL21", "receptor": "CCR7", "category": "stroma_to_t",
     "source": ["Fibro_Inflam", "Endothelial"], "target": ["CD4_T", "CD8_T"]},
    {"axis": "CCL5_CCR5", "ligand": "CCL5", "receptor": "CCR5", "category": "t_to_myeloid",
     "source": ["CD8_T", "NK"], "target": ["Myeloid_SPP1", "Myeloid_APC"]},
    {"axis": "IL6_IL6R", "ligand": "IL6", "receptor": "IL6R", "category": "caf_to_myeloid",
     "source": ["Fibro_Inflam"], "target": ["Myeloid_SPP1", "Treg"]},
    {"axis": "IL10_IL10RA", "ligand": "IL10", "receptor": "IL10RA", "category": "myeloid_to_t",
     "source": ["Myeloid_SPP1"], "target": ["CD8_Exhausted", "Treg"]},
    {"axis": "VEGFA_KDR", "ligand": "VEGFA", "receptor": "KDR", "category": "tumor_to_endothelial",
     "source": ["Malignant", "Fibro_ECM"], "target": ["Endothelial"]},
    {"axis": "VEGFA_FLT1", "ligand": "VEGFA", "receptor": "FLT1", "category": "tumor_to_endothelial",
     "source": ["Malignant", "Myeloid_SPP1"], "target": ["Endothelial"]},
    {"axis": "ANGPT2_TEK", "ligand": "ANGPT2", "receptor": "TEK", "category": "endothelial_endothelial",
     "source": ["Endothelial"], "target": ["Endothelial", "Pericyte"]},
    {"axis": "PGF_FLT1", "ligand": "PGF", "receptor": "FLT1", "category": "caf_to_endothelial",
     "source": ["Fibro_Myo", "Fibro_ECM"], "target": ["Endothelial"]},
    {"axis": "POSTN_ITGAV", "ligand": "POSTN", "receptor": "ITGAV", "category": "caf_to_tumor",
     "source": ["Fibro_ECM"], "target": ["Malignant", "Endothelial"]},
    {"axis": "FN1_ITGB1", "ligand": "FN1", "receptor": "ITGB1", "category": "caf_to_tumor",
     "source": ["Fibro_ECM"], "target": ["Malignant", "CD8_Exhausted"]},
    {"axis": "MIF_CD74", "ligand": "MIF", "receptor": "CD74", "category": "myeloid_to_t",
     "source": ["Myeloid_SPP1", "Myeloid_APC"], "target": ["CD8_Exhausted", "B_Plasma"]},
    {"axis": "CD47_SIRPA", "ligand": "CD47", "receptor": "SIRPA", "category": "tumor_to_myeloid",
     "source": ["Malignant"], "target": ["Myeloid_SPP1", "Myeloid_APC"]},
    {"axis": "LGALS9_HAVCR2", "ligand": "LGALS9", "receptor": "HAVCR2", "category": "tumor_to_t",
     "source": ["Malignant", "Myeloid_SPP1"], "target": ["CD8_Exhausted"]},
    {"axis": "PVR_TIGIT", "ligand": "PVR", "receptor": "TIGIT", "category": "tumor_to_t",
     "source": ["Malignant"], "target": ["CD8_Exhausted", "NK"]},
    {"axis": "CD276_CD28", "ligand": "CD276", "receptor": "CD28", "category": "tumor_to_t",
     "source": ["Malignant", "Endothelial"], "target": ["CD8_T", "CD4_T"]},
    {"axis": "HLAE_KLRC1", "ligand": "HLA-E", "receptor": "KLRC1", "category": "tumor_to_nk",
     "source": ["Malignant"], "target": ["NK", "CD8_T"]},
    {"axis": "CXCL9_CXCR3", "ligand": "CXCL9", "receptor": "CXCR3", "category": "myeloid_to_t",
     "source": ["Myeloid_APC"], "target": ["CD8_T", "CD4_T"]},
    {"axis": "CXCL10_CXCR3", "ligand": "CXCL10", "receptor": "CXCR3", "category": "myeloid_to_t",
     "source": ["Myeloid_APC", "Fibro_Inflam"], "target": ["CD8_T"]},
    {"axis": "CCL2_CCR2", "ligand": "CCL2", "receptor": "CCR2", "category": "tumor_to_myeloid",
     "source": ["Malignant", "Fibro_ECM"], "target": ["Myeloid_SPP1"]},
    {"axis": "CSF1_CSF1R", "ligand": "CSF1", "receptor": "CSF1R", "category": "tumor_to_myeloid",
     "source": ["Malignant", "Fibro_ECM"], "target": ["Myeloid_SPP1"]},
    {"axis": "ICAM1_ITGAL", "ligand": "ICAM1", "receptor": "ITGAL", "category": "endothelial_to_t",
     "source": ["Endothelial"], "target": ["CD8_T", "CD4_T"]},
    {"axis": "JAG1_NOTCH2", "ligand": "JAG1", "receptor": "NOTCH2", "category": "caf_to_tumor",
     "source": ["Fibro_Myo", "Endothelial"], "target": ["Malignant", "Pericyte"]},
    {"axis": "EFNB1_EPHB2", "ligand": "EFNB1", "receptor": "EPHB2", "category": "tumor_to_endothelial",
     "source": ["Malignant"], "target": ["Endothelial"]},
    {"axis": "TIMP1_CD63", "ligand": "TIMP1", "receptor": "CD63", "category": "myeloid_to_t",
     "source": ["Myeloid_SPP1", "Fibro_ECM"], "target": ["CD8_Exhausted", "Malignant"]},
]

AXIS_INDEX: Dict[str, Dict[str, object]] = {str(p["axis"]): p for p in LR_AXES}


def axis_genes(pairs: Optional[List[Dict[str, object]]] = None) -> List[str]:
    """所有配受体轴涉及的基因（供 cBioPortal 拉取与特征集候选）。"""
    genes: List[str] = []
    for pair in (pairs or LR_AXES):
        for key in ("ligand", "receptor"):
            gene = str(pair[key])
            if gene not in genes:
                genes.append(gene)
    return genes


def _mean_expr(expr: pd.DataFrame, gene: str, mask: np.ndarray) -> float:
    if gene not in expr.index or mask.sum() == 0:
        return 0.0
    values = np.asarray(expr.loc[gene].values, dtype=float)[mask]
    return float(np.nanmean(values)) if values.size else 0.0


def _strength(ligand_mean: float, receptor_mean: float) -> float:
    return float(np.sqrt(max(ligand_mean, 0.0) * max(receptor_mean, 0.0)))


def interaction_scores(expr: pd.DataFrame, states: Sequence[str], niche_labels: Sequence[str],
                       focal_niche: str, pairs: Optional[List[Dict[str, object]]] = None,
                       n_perm: int = 200, min_cells: int = 20, seed: int = 0) -> pd.DataFrame:
    """计算目标生态位内外的配受体信号强度与 log2 ratio（含置换 p）。

    expr: 基因×观测（斑点或细胞）表达矩阵，log 空间；
    states: 每个观测的细胞状态（Visium 用反卷积/NNLS 主导状态，CosMx/Xenium 用真实细胞标签）；
    niche_labels: 每个观测所属生态位类型。
    """
    pairs = pairs or LR_AXES
    states = np.asarray([str(s) for s in states])
    niche_labels = np.asarray([str(n) for n in niche_labels])
    inside = niche_labels == str(focal_niche)
    if inside.sum() < min_cells or (~inside).sum() < min_cells:
        return pd.DataFrame()

    rows = []
    for pair in pairs:
        src_states = [str(s) for s in pair["source"]]
        tgt_states = [str(s) for s in pair["target"]]
        src_in = inside & np.isin(states, src_states)
        tgt_in = inside & np.isin(states, tgt_states)
        src_out = (~inside) & np.isin(states, src_states)
        tgt_out = (~inside) & np.isin(states, tgt_states)
        # 任一方向的来源/靶细胞不足时跳过：避免 0 表达导致的极大 log2 ratio 伪信号
        if min(src_in.sum(), tgt_in.sum(), src_out.sum(), tgt_out.sum()) < min_cells:
            continue
        strength_in = _strength(_mean_expr(expr, str(pair["ligand"]), src_in),
                                _mean_expr(expr, str(pair["receptor"]), tgt_in))
        strength_out = _strength(_mean_expr(expr, str(pair["ligand"]), src_out),
                                 _mean_expr(expr, str(pair["receptor"]), tgt_out))
        if strength_in <= 0.0 and strength_out <= 0.0:
            continue
        rows.append({
            "axis": str(pair["axis"]), "category": str(pair["category"]),
            "ligand": str(pair["ligand"]), "receptor": str(pair["receptor"]),
            "source_states": "|".join(src_states), "target_states": "|".join(tgt_states),
            "n_source_inside": int(src_in.sum()), "n_target_inside": int(tgt_in.sum()),
            "strength_inside": strength_in, "strength_outside": strength_out,
            "log2_ratio": float(np.log2((strength_in + 1e-6) / (strength_out + 1e-6))),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table

    rng = np.random.default_rng(seed)
    pvals: List[float] = []
    for _, row in table.iterrows():
        src_states = str(row["source_states"]).split("|")
        tgt_states = str(row["target_states"]).split("|")
        null = []
        for _ in range(int(n_perm)):
            perm = rng.permutation(inside)
            src = perm & np.isin(states, src_states)
            tgt = perm & np.isin(states, tgt_states)
            if src.sum() < 1 or tgt.sum() < 1:
                continue
            s_in = _strength(_mean_expr(expr, str(row["ligand"]), src),
                             _mean_expr(expr, str(row["receptor"]), tgt))
            s_out = _strength(_mean_expr(expr, str(row["ligand"]), (~perm) & np.isin(states, src_states)),
                              _mean_expr(expr, str(row["receptor"]), (~perm) & np.isin(states, tgt_states)))
            null.append(np.log2((s_in + 1e-6) / (s_out + 1e-6)))
        if len(null) < 10:
            pvals.append(np.nan)
            continue
        null_arr = np.asarray(null)
        pvals.append(float((1 + np.sum(np.abs(null_arr) >= abs(row["log2_ratio"]))) / (len(null_arr) + 1)))
    table["p"] = pvals
    finite = table["p"].notna()
    table["fdr"] = np.nan
    if finite.any():
        table.loc[finite, "fdr"] = bh_fdr(table.loc[finite, "p"].values)
    return table.sort_values("log2_ratio", ascending=False).reset_index(drop=True)


def aggregate_by_axis(comm_long: pd.DataFrame, value: str = "log2_ratio") -> pd.DataFrame:
    """把多数据集/多样本的比较结果按配受体轴汇总（含跨样本方向一致性）。"""
    if comm_long.empty:
        return comm_long
    rows = []
    for axis, sub in comm_long.groupby("axis"):
        values = sub[value].astype(float).dropna()
        if values.empty:
            continue
        rows.append({
            "axis": axis,
            "category": sub["category"].iloc[0] if "category" in sub else "",
            "n_samples": int(sub["sample"].nunique()) if "sample" in sub else int(len(sub)),
            "n_cancers": int(sub["cancer"].nunique()) if "cancer" in sub else 1,
            "mean_log2_ratio": float(values.mean()),
            "median_log2_ratio": float(values.median()),
            "positive_fraction": float((values > 0).mean()),
            "p_min": float(sub["p"].min()) if "p" in sub and sub["p"].notna().any() else np.nan,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("mean_log2_ratio", ascending=False).reset_index(drop=True)
    return out


def compare_across_cancers(comm_long: pd.DataFrame, value: str = "log2_ratio",
                          n_perm: int = 500, seed: int = 0,
                          min_cancers: int = 2) -> pd.DataFrame:
    """跨癌种配受体轴比较：癌种间差异是否超过随机（癌种标签置换）。

    统计量：该轴在不同癌种平均值之间的极差（max - min）。
    零分布：在同一条记录集合内随机重排癌种标签后重算极差。
    """
    if comm_long.empty or "cancer" not in comm_long.columns:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for axis, sub in comm_long.groupby("axis"):
        values = sub[value].astype(float).values
        cancers = np.asarray([str(c) for c in sub["cancer"].values])
        uniq = np.unique(cancers)
        if len(uniq) < min_cancers or len(values) < 4:
            continue
        means = {c: values[cancers == c].mean() for c in uniq}
        observed = float(max(means.values()) - min(means.values()))
        null = []
        for _ in range(int(n_perm)):
            perm = rng.permutation(cancers)
            m = [values[perm == c].mean() for c in uniq]
            null.append(float(max(m) - min(m)))
        null_arr = np.asarray(null)
        p = float((1 + np.sum(null_arr >= observed)) / (null_arr.size + 1))
        rows.append({
            "axis": axis,
            "category": sub["category"].iloc[0] if "category" in sub else "",
            "n_cancers": int(len(uniq)),
            "mean_log2_ratio": float(values.mean()),
            "cancer_range": observed,
            "max_cancer": max(means, key=means.get),
            "min_cancer": min(means, key=means.get),
            "positive_fraction": float((values > 0).mean()),
            "cancer_consistency": float(sum(1 for v in means.values() if v > 0) / len(means)),
            "p": p,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["fdr"] = bh_fdr(table["p"].values)
    return table.sort_values("mean_log2_ratio", ascending=False).reset_index(drop=True)


def classify_axes(table: pd.DataFrame, fdr_cutoff: float = 0.1, min_abs_log2: float = 0.5,
                  min_cancer_consistency: float = 0.7) -> pd.DataFrame:
    """把配受体轴分为「跨癌种保守轴」/「癌种特异轴」/「无方向」。"""
    if table.empty:
        return table
    out = table.copy()
    labels = []
    for _, row in out.iterrows():
        consistent = row.get("cancer_consistency", np.nan) >= min_cancer_consistency
        strong = abs(row.get("mean_log2_ratio", 0.0)) >= min_abs_log2
        significant = np.isfinite(row.get("fdr", np.nan)) and row.get("fdr", 1.0) <= fdr_cutoff
        if consistent and strong:
            labels.append("conserved_axis")
        elif significant and strong:
            labels.append("cancer_divergent_axis")
        else:
            labels.append("no_direction")
    out["axis_class"] = labels
    return out.sort_values(["axis_class", "mean_log2_ratio"], ascending=[True, False]).reset_index(drop=True)


def pathway_activity(expr: pd.DataFrame, gene_sets: Dict[str, List[str]],
                     min_genes: int = 3) -> pd.DataFrame:
    """生态位内通路活性（秩和打分），用于通路层面的跨癌种比较。"""
    if expr.empty:
        return pd.DataFrame()
    ranks = expr.rank(axis=0, method="average")
    n = max(expr.shape[0], 1)
    out = {}
    for name, genes in gene_sets.items():
        present = [g for g in genes if g in ranks.index]
        if len(present) < min_genes:
            continue
        out[name] = ((ranks.loc[present].mean(axis=0) / n - 0.5) * 2.0).values
    if not out:
        return pd.DataFrame(index=expr.columns)
    df = pd.DataFrame(out, index=expr.columns)
    return (df - df.mean()) / df.std(ddof=0).replace(0, np.nan)


def niche_vs_nonniche_de(expr: pd.DataFrame, niche_labels: Sequence[str], focal_niche: str,
                         min_cells: int = 20) -> pd.DataFrame:
    """生态位内外差异表达（Welch t 检验），用于核对生态位的分子特征。"""
    from scipy import stats

    labels = np.asarray([str(n) for n in niche_labels])
    inside = labels == str(focal_niche)
    outside = ~inside
    if inside.sum() < min_cells or outside.sum() < min_cells:
        return pd.DataFrame()
    values = np.asarray(expr.values, dtype=float)
    t, p = stats.ttest_ind(values[:, inside], values[:, outside], axis=1, equal_var=False)
    mean_in = values[:, inside].mean(axis=1)
    mean_out = values[:, outside].mean(axis=1)
    out = pd.DataFrame({
        "gene": [str(g) for g in expr.index],
        "mean_inside": mean_in, "mean_outside": mean_out,
        "log2fc": np.log2((mean_in + 1e-6) / (mean_out + 1e-6)),
        "t": np.nan_to_num(t, nan=0.0), "p": np.nan_to_num(p, nan=1.0),
    })
    out["fdr"] = bh_fdr(out["p"].values)
    return out.sort_values("log2fc", ascending=False).reset_index(drop=True)
