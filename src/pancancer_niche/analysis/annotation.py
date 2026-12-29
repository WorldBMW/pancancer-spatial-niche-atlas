"""统一细胞注释：跨癌种共用的谱系标志、细胞状态标志、生态位原型匹配。

注释口径
    1. 谱系（lineage）：9 类粗分（上皮/恶性、T/NK、B/浆、髓系、成纤维、内皮、周细胞、肥大、增殖）；
    2. 状态（state）：17 个细分状态，跨癌种共用同一套名字，保证生态位组成向量可直接比较；
    3. 生态位原型（archetype）：把无监督得到的生态位簇映射到可解释的名字（TLS 型、免疫浸润型、
       髓系抑制型、基质排斥型、血管周边型、肿瘤核心、正常上皮型），只用于命名，不参与聚类。

打分实现不依赖 scanpy：用控制基因（同表达分位）校正的标志基因均值打分，
有 scanpy 时 ``atlas.score_signatures_scanpy`` 可走 sc.tl.score_genes 做一致性对照。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- 标志基因

# 9 类谱系（泛癌通用，取自常规注释惯例）
LINEAGE_MARKERS: Dict[str, List[str]] = {
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "MUC1", "CDH1"],
    "T_NK": ["CD3D", "CD3E", "CD2", "NKG7", "GNLY", "KLRD1"],
    "B_Plasma": ["MS4A1", "CD79A", "MZB1", "JCHAIN", "IGHG1"],
    "Myeloid": ["LYZ", "CD68", "CD14", "FCGR3A", "AIF1", "ITGAX"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "FAP"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "EMCN", "CDH5"],
    "Pericyte": ["RGS5", "ACTA2", "PDGFRB", "MYH11", "TAGLN"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "MS4A2"],
    "Proliferating": ["MKI67", "TOP2A", "CCNB1", "BIRC5", "UBE2C"],
}

# 17 个统一细胞状态（与 configs/params.yaml 的 annotation.states 保持一致）
STATE_SIGNATURES: Dict[str, List[str]] = {
    "Malignant": ["EPCAM", "KRT8", "KRT18", "KRT19", "MUC1", "CEACAM5"],
    "Epithelial_Normal": ["KRT5", "KRT14", "KRT13", "TP63", "SFN"],
    "CD8_T": ["CD8A", "CD8B", "GZMK", "CD3D", "CD3E"],
    "CD8_Exhausted": ["PDCD1", "HAVCR2", "LAG3", "TOX", "TIGIT", "CXCL13", "ENTPD1"],
    "CD4_T": ["IL7R", "CD4", "CCR7", "LTB", "TCF7"],
    "Treg": ["FOXP3", "IL2RA", "TNFRSF18", "CTLA4", "IKZF2"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1"],
    "B_Plasma": ["MS4A1", "CD79A", "MZB1", "JCHAIN", "IGHG1"],
    "Myeloid_SPP1": ["SPP1", "TREM2", "GPNMB", "MMP9", "APOE", "C1QA"],
    "Myeloid_APC": ["CD1C", "CLEC9A", "BATF3", "HLA-DQA1", "ITGAX", "FCER1A"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "MS4A2"],
    "Fibro_Myo": ["ACTA2", "TAGLN", "MYL9", "CNN1", "TPM2"],
    "Fibro_Inflam": ["PDGFRA", "HAS1", "IL6", "CXCL12", "C7", "CFD"],
    "Fibro_ECM": ["COL1A1", "COL3A1", "COL5A1", "FN1", "POSTN", "LUM", "MMP2"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "EMCN", "PLVAP"],
    "Pericyte": ["RGS5", "PDGFRB", "MYH11", "ACTA2"],
    "Proliferating": ["MKI67", "TOP2A", "CCNB1", "BIRC5", "UBE2C"],
}

# 三级淋巴结构（TLS）相关基因（作为生态位特征而非细胞状态）
TLS_SIGNATURE: List[str] = ["CXCL13", "CCL19", "CCL21", "LTB", "CR2", "MS4A1", "CD79B", "PNOC"]

# 生态位原型：状态名 → 权重（未列出的状态权重为 0）
NICHE_ARCHETYPES: Dict[str, Dict[str, float]] = {
    "TLS_like": {"B_Plasma": 1.0, "CD4_T": 0.8, "CD8_T": 0.6, "Fibro_Inflam": 0.5, "Myeloid_APC": 0.4},
    "Immune_infiltrated": {"CD8_T": 1.0, "CD4_T": 0.6, "Myeloid_APC": 0.5, "CD8_Exhausted": 0.4},
    "Myeloid_suppressive": {"Myeloid_SPP1": 1.0, "Treg": 0.6, "CD8_Exhausted": 0.6, "Fibro_ECM": 0.3},
    "Stroma_excluded": {"Fibro_ECM": 1.0, "Fibro_Myo": 0.8, "Malignant": 0.6},
    "Vascular_perivascular": {"Endothelial": 1.0, "Pericyte": 0.8, "Fibro_Myo": 0.3},
    "Tumor_core": {"Malignant": 1.0, "Proliferating": 0.6},
    "Normal_epithelium": {"Epithelial_Normal": 1.0, "Fibro_Myo": 0.2},
}


def canonical_states() -> List[str]:
    """统一状态名列表（顺序固定，便于跨癌种矩阵列对齐）。"""
    return list(STATE_SIGNATURES.keys())


# --------------------------------------------------------------------------- 打分核心


def _as_matrix(expr, genes: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """把输入规整成 观测×基因 稠密矩阵 + 基因名。

    约定：传入 DataFrame 时默认是 基因×观测（行=基因），行列数接近时可用 ``genes`` 显式指定基因名。
    """
    if isinstance(expr, pd.DataFrame):
        values = np.asarray(expr.values, dtype=float)
        if genes is not None:
            # 显式给基因名时按行数判断朝向：行数=基因数 → 基因×观测
            gene_list = [str(g) for g in genes]
            return (values.T if len(gene_list) == expr.shape[0] else values), gene_list
        if expr.shape[0] >= expr.shape[1]:          # 基因×观测
            return values.T, [str(g) for g in expr.index]
        return values, [str(g) for g in expr.columns]
    matrix = np.asarray(expr.todense() if hasattr(expr, "todense") else expr, dtype=float)
    gene_list = [str(g) for g in (genes if genes is not None else range(matrix.shape[1]))]
    return matrix, gene_list


def score_gene_sets(expr, genes: Optional[Sequence[str]] = None,
                    gene_sets: Optional[Dict[str, List[str]]] = None,
                    min_genes: int = 3, n_bins: int = 25, seed: int = 0) -> pd.DataFrame:
    """控制基因校正的基因集打分（scanpy score_genes 的轻量等价实现）。

    对每个基因集：score = mean(集内基因表达) - mean(同表达分位的对照基因表达)，
    再在观测间 z 标准化，使不同基因集之间可比。返回 观测×基因集 的 DataFrame。
    """
    gene_sets = gene_sets or STATE_SIGNATURES
    matrix, gene_list = _as_matrix(expr, genes)
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return pd.DataFrame()
    gene_pos = {}
    for i, g in enumerate(gene_list):
        gene_pos.setdefault(g.upper(), i)

    # 按平均表达把基因分箱，用于抽同表达量级的对照基因
    gene_mean = matrix.mean(axis=0)
    order = np.argsort(gene_mean)
    bins = np.zeros(len(order), dtype=int)
    per_bin = max(1, len(order) // n_bins)
    for rank, pos in enumerate(order):
        bins[pos] = min(rank // per_bin, n_bins - 1)
    rng = np.random.default_rng(seed)
    ctrl_by_bin = {b: np.flatnonzero(bins == b) for b in range(n_bins)}

    scores: Dict[str, np.ndarray] = {}
    for name, markers in gene_sets.items():
        idx = [gene_pos[g.upper()] for g in markers if g.upper() in gene_pos]
        if len(idx) < min_genes:
            continue
        expr_set = matrix[:, idx].mean(axis=1)
        ctrl_idx: List[int] = []
        for i in idx:
            pool = ctrl_by_bin.get(bins[i], np.array([], dtype=int))
            pool = pool[~np.isin(pool, idx)]
            if pool.size == 0:
                continue
            ctrl_idx.append(int(rng.choice(pool)))
        if ctrl_idx:
            expr_set = expr_set - matrix[:, ctrl_idx].mean(axis=1)
        sd = expr_set.std()
        scores[name] = (expr_set - expr_set.mean()) / (sd if sd > 0 else 1.0)
    return pd.DataFrame(scores)


def annotate_lineage(scores: pd.DataFrame, min_margin: float = 0.0) -> pd.DataFrame:
    """按谱系打分最大值给出主要细胞类型，并保留第一、第二名差值作为注释置信度。"""
    if scores.empty:
        raise ValueError("谱系打分为空，请检查基因命名（symbol vs ensembl）")
    out = pd.DataFrame(index=scores.index)
    ordered = np.sort(scores.values, axis=1)
    out["lineage"] = scores.idxmax(axis=1)
    out["lineage_score"] = scores.max(axis=1)
    out["lineage_margin"] = ordered[:, -1] - ordered[:, -2] if scores.shape[1] > 1 else out["lineage_score"]
    out["confident"] = out["lineage_margin"] >= min_margin
    return out


def assign_states(scores: pd.DataFrame, min_score: float = 0.0) -> pd.Series:
    """按统一状态打分最大值贴状态标签；全为负分时标为 Unassigned。"""
    if scores.empty:
        return pd.Series(dtype=object)
    best = scores.idxmax(axis=1)
    best_score = scores.max(axis=1)
    return best.where(best_score > min_score, "Unassigned")


def state_composition(obs: pd.DataFrame, group_key: str, state_key: str) -> pd.DataFrame:
    """分组（样本/癌种）×状态 的细胞比例表。"""
    tab = pd.crosstab(obs[group_key], obs[state_key], normalize="index")
    return tab.fillna(0.0)


# --------------------------------------------------------------------------- 生态位原型


def archetype_vectors(states: Sequence[str],
                      archetypes: Optional[Dict[str, Dict[str, float]]] = None) -> pd.DataFrame:
    """把原型权重展开成 原型×状态 矩阵（缺失状态补 0 并归一化）。"""
    archetypes = archetypes or NICHE_ARCHETYPES
    states = [str(s) for s in states]
    rows = {}
    for name, weights in archetypes.items():
        vec = np.array([float(weights.get(s, 0.0)) for s in states])
        norm = vec.sum()
        rows[name] = vec / norm if norm > 0 else vec
    return pd.DataFrame(rows, index=states).T


def cosine_similarity(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def match_archetype(composition: pd.Series, archetypes: Optional[Dict[str, Dict[str, float]]] = None) -> Tuple[str, float]:
    """把一个生态位的状态组成向量匹配到最接近的原型名（余弦相似度），用于结果可读化。"""
    states = list(composition.index)
    vecs = archetype_vectors(states, archetypes)
    target = np.asarray(composition.values, dtype=float)
    sims = {name: cosine_similarity(target, vecs.loc[name].values) for name in vecs.index}
    if not sims:
        return "Unknown", 0.0
    best = max(sims.items(), key=lambda kv: kv[1])
    return best[0], float(best[1])


def top_states(composition: pd.Series, top_k: int = 5,
               min_fraction: float = 0.05) -> List[str]:
    """生态位内占比最高的若干状态（低于 min_fraction 的不列）。"""
    kept = composition[composition >= min_fraction].sort_values(ascending=False)
    return [str(s) for s in kept.index[:top_k]]


def describe_niche(composition: pd.Series, top_k: int = 4) -> str:
    """生成 "state:fraction" 的可读描述字符串。"""
    row = composition.sort_values(ascending=False)
    return ";".join("%s:%.2f" % (k, v) for k, v in row.head(top_k).items() if v > 0.01)


def niche_signature_genes(composition: pd.Series, min_fraction: float = 0.05,
                          state_genes: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """由目标生态位的组成状态汇总标志基因，作为候选特征集（供 signature 模块使用）。"""
    state_genes = state_genes or STATE_SIGNATURES
    genes: List[str] = []
    for state, frac in composition.sort_values(ascending=False).items():
        if frac < min_fraction:
            continue
        for g in state_genes.get(state, []):
            if g not in genes:
                genes.append(g)
    return genes


def entropy(values: Sequence[float]) -> float:
    """组成向量的香农熵（底 2），用作生态位混合度指标。"""
    arr = np.asarray(values, dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    arr = arr / arr.sum()
    return float(-(arr * np.log2(arr)).sum())


def effective_state_number(values: Sequence[float]) -> float:
    """有效状态数 = 2^熵，直观反映生态位的混合程度。"""
    return float(2 ** entropy(values))


def summarize_states_by_group(state_table: pd.DataFrame, group_col: str,
                              states: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """把生态位/样本级状态表汇总为分组均值（缺失状态补 0），用于跨癌种比较。"""
    states = list(states or canonical_states())
    table = state_table.copy()
    for s in states:
        if s not in table.columns:
            table[s] = 0.0
    out = table.groupby(group_col)[states].mean()
    out["effective_states"] = [effective_state_number(row.values) for _, row in out[states].iterrows()]
    return out
