"""空间数据读取（Visium / Xenium / CosMx）、空间域划分与反卷积。

反卷积默认提供纯 numpy 的 NNLS 基线（scipy.optimize.nnls）；没有单细胞参考时用标志基因打分
（``assign_states_by_markers``）直接给斑点/细胞贴上统一细胞状态标签，两条路径产出同一套表结构。
cell2location / RCTD / CARD 作为可选加速路径，缺失时不影响主流程。
"""

from __future__ import annotations

import gzip
import re
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.sparse as sp
from sklearn.cluster import KMeans

# --------------------------------------------------------------------------- Visium


def load_visium(path):
    """读取 10x Visium 目录（含 filtered_feature_bc_matrix.h5 与 spatial/）。"""
    try:
        import scanpy as sc
    except ImportError as exc:  # pragma: no cover - 环境相关
        raise ImportError("需要 scanpy 读取 Visium：pip install 'scanpy>=1.9,<1.10'") from exc
    adata = sc.read_visium(str(path))
    adata.var_names_make_unique()
    return adata


VISIUM_SUFFIXES = {
    "matrix": ["matrix.mtx.gz", "matrix.mtx"],
    "features": ["features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv"],
    "barcodes": ["barcodes.tsv.gz", "barcodes.tsv"],
    "positions": ["tissue_positions_list.csv.gz", "tissue_positions_list.csv",
                  "tissue_positions.csv.gz", "tissue_positions.csv",
                  "tissue_positions.parquet.csv.gz", "tissue_positions.parquet.csv"],
}


def discover_visium_units(root) -> Dict[str, Dict[str, Path]]:
    """扫描目录，识别所有 Visium 样本单元（兼容 10x 标准目录与 GEO RAW.tar 解压后的散文件）。"""
    root = Path(root)
    units: Dict[str, Dict[str, Path]] = {}

    # 形式 1：10x 标准目录 <sample>/filtered_feature_bc_matrix/*.gz + <sample>/spatial/*
    for mtx in root.rglob("matrix.mtx*"):
        parent = mtx.parent
        barcodes = next(iter(parent.glob("barcodes.tsv*")), None)
        features = next(iter(parent.glob("features.tsv*")), None) or next(iter(parent.glob("genes.tsv*")), None)
        if barcodes is None or features is None:
            continue
        spatial_dir = parent.parent / "spatial"
        positions = None
        if spatial_dir.exists():
            for cand in VISIUM_SUFFIXES["positions"]:
                if (spatial_dir / cand).exists():
                    positions = spatial_dir / cand
                    break
        name = parent.parent.name if spatial_dir.exists() else parent.name
        units[name] = {"matrix": mtx, "features": features, "barcodes": barcodes, "positions": positions}

    # 形式 2：GEO 补充文件散放（同一前缀 + 不同后缀）
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        for kind, suffixes in VISIUM_SUFFIXES.items():
            for suf in suffixes:
                if name.endswith(suf):
                    prefix = name[: -len(suf)].rstrip("_.")
                    unit = units.setdefault(prefix, {})
                    unit.setdefault(kind, path)
                    break
    return {k: v for k, v in units.items() if "matrix" in v and "features" in v and "barcodes" in v}


def _read_positions(path) -> pd.DataFrame:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(str(path), "rt", encoding="utf-8", errors="ignore") as fh:
        head = fh.readline()
    has_header = "barcode" in head.lower()
    with opener(str(path), "rt", encoding="utf-8", errors="ignore") as fh:
        df = pd.read_csv(fh, header=0 if has_header else None, sep=",")
    if not has_header:
        df.columns = ["barcode", "in_tissue", "array_row", "array_col",
                      "pxl_row_in_fullres", "pxl_col_in_fullres"][: df.shape[1]]
    df = df.rename(columns={"pxl_col_in_fullres": "x", "pxl_row_in_fullres": "y"})
    return df.set_index("barcode")


def load_visium_unit(unit: Dict[str, Path]) -> Dict:
    """读取单个 Visium 样本：返回 counts(斑点×基因 CSR)、genes、barcodes、coords。"""
    from scipy.io import mmread

    barcodes = pd.read_csv(unit["barcodes"], sep="\t", header=None)[0].astype(str).tolist()
    genes = pd.read_csv(unit["features"], sep="\t", header=None)[1].astype(str).tolist()
    mat = sp.csr_matrix(mmread(str(unit["matrix"])))
    if mat.shape[0] != len(barcodes) and mat.shape[1] == len(barcodes):
        mat = mat.T.tocsr()
    if mat.shape[0] != len(barcodes) or mat.shape[1] != len(genes):
        raise ValueError("矩阵维度 %s 与 barcodes(%d)/features(%d) 不匹配: %s"
                         % (mat.shape, len(barcodes), len(genes), unit["matrix"]))
    coords = None
    if unit.get("positions") is not None:
        pos = _read_positions(unit["positions"])
        pos = pos.reindex(barcodes)
        coords = pos[["x", "y"]].values.astype(float)
        if np.isnan(coords).all():
            coords = None
    if coords is None:
        coords = np.column_stack([np.arange(len(barcodes), dtype=float), np.zeros(len(barcodes))])
    return {"counts": mat, "genes": genes, "barcodes": barcodes, "coords": coords}


# --------------------------------------------------------------------------- Xenium


def load_xenium_cells(path) -> pd.DataFrame:
    """读取 Xenium 的 cells.csv.gz（cell_id / x_centroid / y_centroid / cluster）。"""
    path = Path(path)
    candidates = list(path.rglob("*cells.csv.gz")) + list(path.rglob("*cells.csv"))
    if not candidates:
        raise FileNotFoundError("未在 %s 找到 cells.csv(.gz)" % path)
    f = candidates[0]
    opener = gzip.open if f.name.endswith(".gz") else open
    with opener(str(f), "rt", encoding="utf-8", errors="ignore") as fh:
        df = pd.read_csv(fh)
    rename = {}
    for col in df.columns:
        low = col.lower()
        if low in ("cell_id", "cell"):
            rename[col] = "cell_id"
        elif "x_centroid" in low or low == "x":
            rename[col] = "x"
        elif "y_centroid" in low or low == "y":
            rename[col] = "y"
        elif "cluster" in low or "cell_type" in low:
            rename[col] = "cluster"
    return df.rename(columns=rename)


_CONTROL_PROBE = re.compile(r"^(systemcontrol|negprb|negcontrol|blank|unassigned|deprecated|antisense)", re.I)


def is_control_probe(name: str) -> bool:
    """判断是否为空间平台的技术对照探针（CosMx SystemControl/NegPrb、Xenium BLANK/NegControl 等）。"""
    return bool(_CONTROL_PROBE.match(str(name).strip()))


def _drop_control_probes(mat, genes: List[str]):
    """从矩阵中剔除技术对照探针，返回 (mat, genes)。"""
    keep = [i for i, g in enumerate(genes) if not is_control_probe(g)]
    if len(keep) == len(genes):
        return mat, genes
    return mat[:, keep], [genes[i] for i in keep]


def load_xenium_matrix(path) -> Tuple[sp.csr_matrix, List[str], List[str]]:
    """读取 Xenium cell_feature_matrix（mtx + features + barcodes），返回 细胞×基因 CSR。

    优先使用已解压目录（含 matrix.mtx*）；否则自动从 ``*cell_feature_matrix*.tar[.gz]`` 解压到临时目录。
    注意：10x 官方 cell_feature_matrix.tar.gz 实际可能是未压缩 tar，统一用 ``r:*`` 打开。
    """
    from scipy.io import mmread

    path = Path(path)

    def _read_dir(base: Path):
        mtxs = sorted(base.rglob("matrix.mtx*"))
        feats = sorted(base.rglob("features.tsv*"))
        barcs = sorted(base.rglob("barcodes.tsv*"))
        if not (mtxs and feats and barcs):
            return None
        mat = mmread(str(mtxs[0])).tocsr()
        with (gzip.open if str(barcs[0]).endswith(".gz") else open)(str(barcs[0]), "rt") as fh:
            cells = [l.strip() for l in fh]
        with (gzip.open if str(feats[0]).endswith(".gz") else open)(str(feats[0]), "rt") as fh:
            genes = [l.rstrip("\n").split("\t")[1] if "\t" in l else l.strip() for l in fh]
        # Xenium 的 matrix.mtx 是 基因×细胞，统一转成 细胞×基因
        if mat.shape[0] != len(cells) and mat.shape[1] == len(cells):
            mat = mat.T.tocsr()
        mat, genes = _drop_control_probes(mat, genes)
        return mat, genes, cells

    direct = _read_dir(path)
    if direct is not None:
        return direct

    tars = sorted(path.rglob("*cell_feature_matrix*.tar.gz")) + sorted(path.rglob("*cell_feature_matrix*.tar"))
    if not tars:
        raise FileNotFoundError("未找到 Xenium cell_feature_matrix（解压目录或 *cell_feature_matrix*.tar.gz）")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(str(tars[0]), "r:*") as tf:
            tf.extractall(tmp)
        found = _read_dir(Path(tmp))
        if found is None:
            raise FileNotFoundError("Xenium cell_feature_matrix 内容不完整: %s" % tars[0])
        return found


# --------------------------------------------------------------------------- CosMx


def load_cosmx(path) -> Dict:
    """读取 NanoString CosMx SMI 输出：exprMat(cells×genes csv) + metadata(坐标/细胞类型)。

    返回 {'counts'(细胞×基因 CSR), 'genes', 'cells', 'coords', 'cell_type'}。
    """
    path = Path(path)
    expr_files = sorted(path.rglob("*exprMat*.csv.gz")) + sorted(path.rglob("*exprMat*.csv"))
    if not expr_files:
        raise FileNotFoundError("未在 %s 找到 CosMx exprMat 文件" % path)
    # 先读表头建 dtype：基因列直接 float32 解析，避免先整体读成 object 字符串
    # （大 CosMx 矩阵 10万×6000 ≈ 6 亿值，object 中间态可达数十 GB，会 OOM）。
    _head = pd.read_csv(expr_files[0], nrows=0)
    _id_set = {c for c in _head.columns if str(c).lower() in ("fov", "cell_id", "cellid", "cell")}
    _dtype = {c: ("string" if c in _id_set else "float32") for c in _head.columns}
    df = pd.read_csv(expr_files[0], dtype=_dtype)
    id_cols = [c for c in df.columns if c.lower() in ("fov", "cell_id", "cellid", "cell")]
    # 排除 CosMx 的阴性对照探针（SystemControl/NegPrb 等）与注释列
    genes = [c for c in df.columns if c not in id_cols and not is_control_probe(c)]
    cell_ids = df["cell_ID"].astype(str).values if "cell_ID" in df.columns else np.arange(len(df)).astype(str)
    if "fov" in df.columns:
        cell_ids = np.array(["%s_%s" % (f, c) for f, c in zip(df["fov"].astype(str), cell_ids)])
    counts = sp.csr_matrix(df[genes].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype("float32"))
    fov = df["fov"].astype(str).values if "fov" in df.columns else None

    coords = np.column_stack([np.arange(len(cell_ids), dtype=float), np.zeros(len(cell_ids))])
    cell_type = None
    meta_files = sorted(path.rglob("*metadata*.csv.gz")) + sorted(path.rglob("*metadata*.csv"))
    if meta_files:
        meta = pd.read_csv(meta_files[0], low_memory=False)
        meta.columns = [str(c) for c in meta.columns]
        low_map = {c: c.lower() for c in meta.columns}

        def _find(axis: str) -> Optional[str]:
            # 优先全局像素坐标（多 FOV 时局部坐标不可比），其次任意 px 坐标
            for want_global in (True, False):
                for col, low in low_map.items():
                    if axis not in low:
                        continue
                    if "centroid" not in low and "center" not in low and not low.startswith(axis + "_"):
                        continue
                    if want_global and "global" not in low:
                        continue
                    if "px" not in low and "global" not in low:
                        continue
                    return col
            return None

        x_col, y_col = _find("x"), _find("y")
        ct_col = next((c for c in meta.columns if "cell_type" in c.lower() or c.lower() == "celltype"), None)
        if "cell_ID" in meta.columns:
            mid = meta["cell_ID"].astype(str)
            if "fov" in meta.columns:
                mid = meta["fov"].astype(str) + "_" + mid
            meta = meta.assign(_id=mid.values).set_index("_id")
        elif "cell" in meta.columns:
            meta = meta.assign(_id=meta["cell"].astype(str).values).set_index("_id")
        if x_col and y_col:
            xy = meta.reindex(cell_ids)[[x_col, y_col]].apply(pd.to_numeric, errors="coerce")
            if xy.notna().any().all():
                coords = xy.fillna(0.0).values.astype(float)
        if ct_col:
            cell_type = pd.Series(meta.reindex(cell_ids)[ct_col].astype(str).values, index=cell_ids)
    return {"counts": counts, "genes": genes, "cells": list(cell_ids),
            "coords": np.asarray(coords, dtype=float), "cell_type": cell_type, "fov": fov}


# --------------------------------------------------------------------------- 反卷积


def build_reference(sc_counts, sc_labels: pd.Series, genes: Optional[List[str]] = None,
                    n_markers: int = 50) -> pd.DataFrame:
    """由单细胞构建 细胞状态×基因 参考矩阵（每状态取相对特异基因的均值表达）。"""
    genes_all = np.asarray(genes) if genes is not None else np.arange(sc_counts.shape[1]).astype(str)
    labels = pd.Series(np.asarray(sc_labels), index=np.arange(sc_counts.shape[0]))
    dense = np.asarray(sc_counts.todense()) if sp.issparse(sc_counts) else np.asarray(sc_counts)
    profiles = {}
    for state, idx in labels.groupby(labels).groups.items():
        profiles[state] = dense[np.asarray(idx)].mean(axis=0)
    ref = pd.DataFrame(profiles, index=genes_all).T  # 状态×基因
    if n_markers and ref.shape[1] > n_markers:
        specificity = ref.div(ref.mean(axis=0) + 1e-9, axis=1)
        top_genes = specificity.mean(axis=0).sort_values(ascending=False).index[: n_markers * ref.shape[0]]
        ref = ref[list(top_genes)]
    return ref


def deconvolve_nnls(st_counts, st_genes: List[str], ref: pd.DataFrame,
                    min_genes: int = 20) -> pd.DataFrame:
    """NNLS 反卷积基线：每个斑点估计各细胞状态比例（归一化为和为 1）。"""
    common = [g for g in st_genes if g in set(ref.columns)]
    if len(common) < min_genes:
        raise ValueError("斑点与参考共同基因过少（%d），请检查基因名规范" % len(common))
    idx = [st_genes.index(g) for g in common]
    Y = np.asarray(st_counts.todense() if sp.issparse(st_counts) else st_counts)[:, idx]
    A = ref[common].values.T
    out = np.zeros((Y.shape[0], A.shape[1]))
    for i in range(Y.shape[0]):
        y = Y[i]
        if y.sum() <= 0:
            continue
        w, _ = scipy.optimize.nnls(A, y)
        s = w.sum()
        out[i] = w / s if s > 0 else w
    return pd.DataFrame(out, columns=list(ref.index))


def assign_states_by_markers(counts, genes: List[str], signatures: Dict[str, List[str]],
                             min_genes: int = 2) -> pd.DataFrame:
    """没有单细胞参考时，用统一标志基因集给每个斑点/细胞打分并归一化（行和为 1）。

    打分 = 该状态标志基因的平均表达 / 全部状态平均表达之和，输出可直接当组成矩阵用。
    """
    mat = counts.todense() if sp.issparse(counts) else np.asarray(counts)
    gene_index = {str(g): i for i, g in enumerate(genes)}
    scores = {}
    for state, markers in signatures.items():
        idx = [gene_index[g] for g in markers if g in gene_index]
        if len(idx) < min_genes:
            continue
        sub = np.asarray(mat)[:, idx]
        scores[state] = np.asarray(sub.mean(axis=1)).ravel()
    if not scores:
        raise ValueError("标志基因与数据基因名几乎无交集，请检查基因命名（symbol vs ensembl）")
    df = pd.DataFrame(scores)
    df = df.clip(lower=0)
    total = df.sum(axis=1).replace(0, np.nan)
    return df.div(total, axis=0).fillna(0.0)


def deconvolve_cell2location(*args, **kwargs):  # pragma: no cover - 可选重型方法
    """cell2location 包装（需要 GPU 与 cell2location 包），接口保留以便切换方法比较。"""
    try:
        import cell2location  # noqa: F401
    except ImportError as exc:
        raise ImportError("需要 cell2location：pip install cell2location") from exc
    raise NotImplementedError("请按 cell2location 官方流程训练参考模型后回填此函数")


# --------------------------------------------------------------------------- 空间域


def spatial_domains(coords: np.ndarray, features: np.ndarray, n_domains: int = 8,
                    n_pcs: int = 15, smooth_rounds: int = 2, k: int = 6, seed: int = 0) -> np.ndarray:
    """空间域划分：特征 PCA + 空间邻域平滑 + KMeans（比纯表达聚类更贴合组织学区域）。"""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    feats = np.asarray(features, dtype=float)
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
    n_comp = max(2, min(n_pcs, feats.shape[1] - 1, feats.shape[0] - 1))
    pcs = PCA(n_components=n_comp, random_state=seed).fit_transform(feats)

    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coords))).fit(coords)
    _, idx = nn.kneighbors(coords)
    smoothed = pcs.copy()
    for _ in range(smooth_rounds):
        smoothed = smoothed[idx].mean(axis=1)
    n_clusters = max(2, min(int(n_domains), len(coords)))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(smoothed)
    return km.labels_


def domain_marker_genes(expr: np.ndarray, genes: List[str], domains: np.ndarray,
                        top_n: int = 10) -> Dict[int, List[str]]:
    """每个空间域相对其余区域的高表达基因（用于人工核对域的组织学身份）。"""
    genes = np.asarray(genes)
    out: Dict[int, List[str]] = {}
    for d in np.unique(domains):
        inside = np.asarray(expr)[domains == d].mean(axis=0)
        outside = np.asarray(expr)[domains != d].mean(axis=0)
        score = inside - outside
        order = np.argsort(score)[::-1][:top_n]
        out[int(d)] = [str(g) for g in genes[order]]
    return out


def normalize_counts(counts, *, target_sum: float = 1e4, log: bool = True) -> np.ndarray:
    """斑点/细胞级归一化：总量归一到 target_sum 后取 log1p，返回 观测×基因 稠密矩阵。"""
    dense = np.asarray(counts.todense() if sp.issparse(counts) else counts, dtype=np.float64)
    total = dense.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    out = dense / total * target_sum
    return np.log1p(out) if log else out


# --------------------------------------------------------------------------- 空间邻域


def spatial_knn(coords, k: int = 6) -> np.ndarray:
    """返回每个点的 k 个最近邻索引（不含自身），用 cKDTree 实现。"""
    from scipy.spatial import cKDTree

    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[0] < 2:
        raise ValueError("坐标矩阵需要为 (n, 2) 且至少 2 个点")
    k_eff = min(int(k) + 1, coords.shape[0])
    _, idx = cKDTree(coords).query(coords, k=k_eff)
    return np.atleast_2d(idx)[:, 1:]


def neighborhood_composition(states, knn: np.ndarray,
                             state_names: Optional[List[str]] = None) -> pd.DataFrame:
    """邻域状态组成矩阵：每行是一个中心点邻域内各状态的占比。"""
    states = np.asarray([str(s) for s in states])
    names = list(state_names) if state_names is not None else sorted(pd.unique(states))
    codes = pd.Categorical(states, categories=names).codes
    valid = codes >= 0
    onehot = np.zeros((len(codes), len(names)))
    onehot[np.arange(len(codes))[valid], codes[valid]] = 1.0
    comp = onehot[knn].mean(axis=1)
    return pd.DataFrame(comp, columns=names)


def cluster_neighborhoods(comp: pd.DataFrame, n_clusters: int = 8, seed: int = 0) -> np.ndarray:
    """邻域组成聚类 → 候选生态位标签。"""
    n = int(max(2, min(n_clusters, len(comp))))
    km = KMeans(n_clusters=n, n_init=10, random_state=seed).fit(comp.values)
    return km.labels_


def tumor_distance(coords, states, tumor_states) -> np.ndarray:
    """每个点到最近恶性/肿瘤状态点的距离（单位取决于输入坐标）。"""
    from scipy.spatial import cKDTree

    coords = np.asarray(coords, dtype=float)
    is_tumor = np.isin(np.asarray([str(s) for s in states]),
                       [str(s) for s in tumor_states])
    if not is_tumor.any():
        return np.full(len(coords), np.nan)
    dist, _ = cKDTree(coords[is_tumor]).query(coords, k=1)
    return dist
