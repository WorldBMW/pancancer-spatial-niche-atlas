"""跨癌种单细胞图谱整合入口。

职责
    1. 读取各癌种 scRNA-seq 矩阵（10x 三件套 / 表达表 / h5ad），统一为 AnnData；
    2. 质控、归一化、PCA；
    3. 跨癌种批次整合：harmony（默认）/ scVI / 仅 PCA；harmonypy、scvi、scanpy 全部懒加载，
       环境缺依赖时退化为 PCA 路径并在日志里说明，流程不中断；
    4. 癌种批次混淆指标：同批次最近邻比例（kBET 近似）、iLISI 近似熵与归一化 iLISI；
    5. 统一标志基因谱系注释（scanpy 可用时走 sc.tl.score_genes，否则走控制基因校正的 numpy 实现）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import annotation as ann


# --------------------------------------------------------------------------- 读取


def _scanpy():
    import scanpy as sc
    return sc


def _anndata():
    import anndata as ad
    return ad


def find_matrix_file(dataset_dir) -> Optional[Path]:
    """在数据集目录里找可直接读的表达矩阵（10x 三件套 / counts / expr / matrix 表）。"""
    d = Path(dataset_dir)
    if not d.exists():
        return None
    mtx = sorted(d.rglob("matrix.mtx*"))
    if mtx:
        return mtx[0]
    h5 = sorted(d.rglob("*.h5ad"))
    if h5:
        return h5[0]
    candidates = [p for p in sorted(d.rglob("*"))
                  if p.is_file()
                  and not p.name.endswith((".tar", ".tar.gz", ".tgz"))
                  and any(k in p.name.lower() for k in ("count", "expr", "matrix", "dge", "umi", "tpm", "all_data"))
                  and not p.name.startswith("_")]
    return candidates[0] if candidates else None


def read_sc_matrix(path, usecols=None) -> "object":
    """把各种形态的表达矩阵读成 AnnData（细胞×基因）。

    支持：h5ad、10x mtx 三件套、csv/tsv(.gz) 表达表（基因×细胞或细胞×基因，按维度启发式判断）。
    usecols 仅对文本表达表生效：只读指定列（细胞），用于超宽矩阵的读时早采样。
    """
    path = Path(path)
    ad = _anndata()
    if path.suffix == ".h5ad":
        return ad.read_h5ad(str(path))
    if path.name.startswith("matrix.mtx"):
        sc = _scanpy()
        return sc.read_10x_mtx(str(path.parent), var_names="gene_symbols", cache=False)

    from ..data import bulk as bulkmod

    df = bulkmod.read_expression_table(path, usecols=usecols)
    df = df.fillna(0.0)
    # 只丢弃索引为空的行（空行解析产物），不丢"在子样本中全零"的基因：
    # 否则细胞早采样会人为缩减每个癌种的基因集，拉低跨癌种共同基因空间。
    df = df.loc[df.index.notna()]
    # 清洗行名：去掉首尾空白与引号（GEO 部分矩阵基因名被单引号包裹，如 'C9orf152'），
    # 并丢弃不像基因的注释行（含空格、元数据描述等，如 HNSC 的 "processed by Maxima enzyme"），
    # 否则会污染基因轴识别并导致跨癌种基因名无法对齐。
    df.index = df.index.astype(str).str.strip().str.strip("\"'")
    keep = [_looks_like_gene_name(x) for x in df.index]
    if keep and any(keep) and not all(keep):
        df = df.iloc[keep]
    adata = ad.AnnData(X=sp.csr_matrix(df.values.astype("float32")),
                       obs=pd.DataFrame(index=df.index.astype(str)),
                       var=pd.DataFrame(index=df.columns.astype(str)))
    return orient_cells_by_genes(adata)


# --------------------------------------------------------------------------- 多格式数据集读取


def _is_annotation_file(name: str) -> bool:
    """文件名是否像注释/元数据而非表达矩阵。"""
    low = name.lower()
    return any(k in low for k in ("annotation", "annot", "metadata", "meta", "_label", "labels",
                                  "series_matrix", "celltype", "qc_celltype", "_manifest", "filelist"))


def _looks_like_expression_table(path) -> bool:
    """启发式：以首列为索引读入，索引像基因符号（不全是数字）→ 视为表达表。

    用 index_col=0 是因为部分 GEO 矩阵首列是基因名但没有列表头（如 STAD/ESCA），
    此时默认按列读会把计数列误判为"首列"。
    """
    try:
        df = pd.read_csv(path, sep=None, engine="python", nrows=5, index_col=0)
    except Exception:
        return False
    if df.shape[1] < 1:
        return False
    idx = df.index.astype(str)
    n_numeric = pd.to_numeric(idx, errors="coerce").notna().sum()
    return n_numeric < len(idx)


def _looks_like_barcode(name: str) -> bool:
    """识别单细胞条码：(1) 含 ≥10bp 连续 ACGT（10x/常规测序）；
    (2) 含板孔坐标（_D06_ / -G07 / _P15_）或以 _comb 结尾（HNSC/GBM 等板建库）。

    用最长 ACGT 连续段而非整体占比，可正确识别带样本前缀/后缀的条码
    （如 KUL01-T_AAACCTGGTCTTTCAT、AAACCTGAGAAACCGC_LN_05），同时避免把
    基因符号误判为条码；板孔坐标模式也不会命中 HGNC 基因符号。
    """
    import re
    name = str(name).strip()
    runs = re.findall(r"[ACGTacgt]+", name)
    if max((len(r) for r in runs), default=0) >= 10:
        return True
    if re.search(r"(?:^|[_-])(?:P\d+[_-])?[A-Pa-p][0-9]{2}(?:[_-]|$)", name):
        return True
    if name.endswith("_comb") and "_" in name:
        return True
    return False


def _looks_like_gene_name(name: str) -> bool:
    """行名是否像基因符号（含 Ensembl / HGNC），排除条码与含空格的元数据描述行。"""
    import re
    name = str(name).strip()
    if not (1 <= len(name) <= 40):
        return False
    if " " in name or "\t" in name:          # 含空格 → 元数据描述行（如 "processed by ..."）
        return False
    if _looks_like_barcode(name):
        return False
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9._-]*$", name))


def _pick_cell_columns(path, max_cells: int):
    """若表达表的列是细胞条码且列数 > max_cells，随机返回 max_cells 个列名；否则返回 None。

    用于超宽矩阵的读时早采样：只读需要的细胞列，显著降低峰值内存与耗时。
    """
    try:
        head = pd.read_csv(path, sep=None, engine="python", nrows=0, index_col=0)
    except Exception:
        return None
    cols = [str(c) for c in head.columns]
    if len(cols) <= max_cells:
        return None
    sample = cols[:300]
    hits = sum(1 for x in sample if _looks_like_barcode(x))
    if not sample or hits / len(sample) < 0.4:
        return None
    rng = np.random.RandomState(0)
    return list(rng.choice(cols, size=max_cells, replace=False))


def _gene_axis_score(names) -> float:
    """一组标签有多像基因符号（Ensembl / 大写基因名），不像 ACGT 条码。"""
    import re
    s = [str(x) for x in list(names)[:500]]
    if not s:
        return 0.0
    pat = re.compile(r"^(ENSG\d+(\.\d+)?|[A-Za-z][A-Za-z0-9._-]*)$")
    hits = 0
    for x in s:
        if 1 <= len(x) <= 30 and pat.match(x) and not _looks_like_barcode(x):
            hits += 1
    return hits / len(s)


def orient_cells_by_genes(adata) -> "object":
    """自动识别基因轴并转置为 细胞×基因（不同数据集存储方向不一致）。"""
    obs_s = _gene_axis_score(adata.obs_names)
    var_s = _gene_axis_score(adata.var_names)
    if obs_s > var_s + 0.05:        # obs 更像基因 → 转置
        adata = adata.T
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    return adata


def _read_mtx_unit(mtx_path) -> "object":
    """读单个 10x mtx 单元：在同目录找配套 genes/barcodes（支持非标准命名与 .gz 压缩）。"""
    from scipy import io as sio
    import gzip

    p = Path(mtx_path)
    d = p.parent
    name = p.name
    prefix = name
    for suf in (".mtx.gz", ".mtx"):
        if name.endswith(suf):
            prefix = name[: -len(suf)]
            break

    def find_sibling(keys):
        # 逐步缩短前缀（去掉末尾 _xxx 段）：兼容 count_matrix_sparse.mtx（共享前缀
        # 是 count_matrix）与 GSMxxx_T59_matrix.mtx（共享前缀是 GSMxxx_T59）等命名。
        pfx = prefix
        while len(pfx) >= 3:
            cands = sorted(c for c in d.glob(pfx + "*")
                           if c.is_file() and c != p and not c.name.endswith(".part"))
            for c in cands:
                if any(k in c.name.lower() for k in keys):
                    return c
            pfx = pfx.rsplit("_", 1)[0] if "_" in pfx else ""
        return None

    gene_file = find_sibling(("gene", "feature"))
    barcode_file = find_sibling(("barcode",))

    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rb") as fh:
        mat = sio.mmread(fh).tocsr()

    ad = _anndata().AnnData(X=mat)
    if gene_file is not None:
        gdf = pd.read_csv(gene_file, sep="\t", header=None, dtype=str)
        # 10x features 文件常为 [Ensembl_ID, gene_symbol, feature_type]；
        # 若第 0 列以 Ensembl 为主，则改用第 1 列的基因符号，保证跨数据集命名空间一致。
        if (gdf.shape[1] > 1 and
                gdf.iloc[:200, 0].astype(str).str.startswith("ENSG").mean() > 0.5):
            genes = gdf.iloc[:, 1].astype(str).values
        else:
            genes = gdf.iloc[:, 0].astype(str).values
        if len(genes) == ad.n_vars:
            ad.var_names = genes
        elif len(genes) == ad.n_obs:
            ad.obs_names = genes
    if barcode_file is not None:
        bopener = gzip.open if barcode_file.name.endswith(".gz") else open
        barcodes = pd.read_csv(barcode_file, sep="\t", header=None).iloc[:, 0].astype(str).values
        if len(barcodes) == ad.n_obs:
            ad.obs_names = barcodes
        elif len(barcodes) == ad.n_vars:
            ad.var_names = barcodes
    return orient_cells_by_genes(ad)


def _merge_adatas(adatas):
    """合并多个 AnnData（基因外连接，缺失补 0）。"""
    if len(adatas) == 1:
        a = adatas[0]
        a.var_names_make_unique()
        a.obs_names_make_unique()
        return a
    try:
        merged = _anndata().concat(adatas, join="outer", fill_value=0, merge="same")
    except Exception:  # noqa: BLE001 - 版本兼容回退：手动稀疏外连接
        import scipy.sparse as sp
        gene_list, gene2idx = [], {}
        for a in adatas:
            for g in a.var_names.astype(str):
                if g not in gene2idx:
                    gene2idx[g] = len(gene_list)
                    gene_list.append(g)
        rows, obs = [], []
        for a in adatas:
            X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
            cols = np.array([gene2idx[g] for g in a.var_names.astype(str)], dtype=int)
            X2 = sp.csr_matrix((X.data, cols[X.indices], X.indptr),
                               shape=(X.shape[0], len(gene_list)))
            rows.append(X2)
            obs.extend(a.obs_names.astype(str).tolist())
        merged = _anndata().AnnData(X=sp.vstack(rows), obs=pd.DataFrame(index=obs),
                                    var=pd.DataFrame(index=gene_list))
    merged.var_names_make_unique()
    merged.obs_names_make_unique()
    return merged


_ENSG_MAP_CACHE: Optional[dict] = None


def _build_ensg_map() -> dict:
    """从项目内的 10x genes/features 文件构建 Ensembl ID → HGNC 符号映射（模块级缓存）。

    用于把不同数据集混用的 Ensembl / 符号命名空间统一到符号，使跨癌种基因交集非空。
    """
    global _ENSG_MAP_CACHE
    if _ENSG_MAP_CACHE is not None:
        return _ENSG_MAP_CACHE
    m: dict = {}
    for root in (Path("data/raw"),):
        if not root.exists():
            continue
        for gf in root.rglob("*"):
            if not gf.is_file():
                continue
            low = gf.name.lower()
            if not (("gene" in low or "feature" in low)
                    and low.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz"))):
                continue
            try:
                gdf = pd.read_csv(gf, sep="\t", header=None, dtype=str, nrows=60000)
            except Exception:  # noqa: BLE001
                continue
            if gdf.shape[1] < 2:
                continue
            if gdf.iloc[:, 0].astype(str).str.startswith("ENSG").mean() < 0.5:
                continue
            for eid, sym in zip(gdf.iloc[:, 0].astype(str), gdf.iloc[:, 1].astype(str)):
                eid = str(eid).split(".")[0]
                if eid.startswith("ENSG") and sym and sym not in ("", "nan", "None", "NaN"):
                    m.setdefault(eid, sym)
    _ENSG_MAP_CACHE = m
    return m


def normalize_gene_ids(adata) -> "object":
    """统一 var_names 命名空间：Ensembl ID（含版本号）→ HGNC 符号；并对重复符号的列求和。"""
    m = _build_ensg_map()

    def conv(g):
        g = str(g)
        return m.get(g.split(".")[0], g) if g.startswith("ENSG") else g

    names = np.array([conv(g) for g in adata.var_names], dtype=object)
    uniq, inv = np.unique(names, return_inverse=True)
    if len(uniq) < len(names):
        X = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
        sel = sp.csr_matrix((np.ones(len(inv)), (np.arange(len(inv)), inv)),
                            shape=(len(names), len(uniq)))
        X2 = X @ sel
        adata = _anndata().AnnData(X=X2, obs=adata.obs, var=pd.DataFrame(index=uniq))
    else:
        adata.var_names = pd.Index(names)
    adata.var_names_make_unique()
    return adata


def read_sc_dataset(dataset_dir, max_cells: Optional[int] = None) -> Optional["object"]:
    """读取一个数据集目录下的全部表达矩阵并合并为单个 AnnData。

    自动识别（按优先级）：
      1. 10x HDF5（*.h5）：scanpy.read_10x_h5，多个样本合并；
      2. 10x mtx 三件套（*.mtx / *.mtx.gz，非标准命名也行）：同目录配 genes/barcodes，多样本合并；
      3. 表达表（含 count/expr/matrix/dge/umi/tpm/all_data 关键词，或可解析为数值矩阵的文本表）：多个合并；
         同时存在 raw/count 与 tpm/log 版本时只取 raw 组，避免重复计数。
    """
    d = Path(dataset_dir)
    if not d.exists():
        return None

    # 1) 10x HDF5
    h5s = sorted(p for p in d.rglob("*.h5") if p.is_file() and not p.name.startswith("_"))
    if h5s:
        sc = _scanpy()
        units = []
        for h in h5s:
            try:
                a = sc.read_10x_h5(str(h))
                a = orient_cells_by_genes(a)
                units.append(a)
            except Exception:  # noqa: BLE001
                continue
        if units:
            return normalize_gene_ids(_merge_adatas(units))

    # 2) 10x mtx（任意命名，含 .gz）
    mtxfiles = sorted(p for p in d.rglob("*") if p.is_file() and not p.name.startswith("_")
                      and p.name.endswith((".mtx", ".mtx.gz")))
    if mtxfiles:
        units = []
        for m in mtxfiles:
            try:
                units.append(_read_mtx_unit(m))
            except Exception:  # noqa: BLE001
                continue
        if units:
            return normalize_gene_ids(_merge_adatas(units))

    # 3) 表达表
    kw = ("count", "expr", "matrix", "dge", "umi", "tpm", "all_data")
    exts = (".txt", ".tsv", ".csv", ".txt.gz", ".tsv.gz", ".csv.gz")
    tables = sorted(p for p in d.rglob("*") if p.is_file() and not p.name.startswith("_")
                    and p.name.lower().endswith(exts) and not _is_annotation_file(p.name)
                    and (any(k in p.name.lower() for k in kw) or _looks_like_expression_table(p)))

    def rank(p):
        low = p.name.lower()
        if any(k in low for k in ("raw", "count", "umi", "dge")):
            return 0
        if any(k in low for k in ("tpm", "log", "processed")):
            return 2
        return 1

    if tables and any(rank(p) == 0 for p in tables):
        tables = [p for p in tables if rank(p) == 0]
    units = []
    for t in tables:
        try:
            usecols = _pick_cell_columns(t, max_cells) if max_cells else None
            units.append(read_sc_matrix(t, usecols=usecols))
        except Exception:  # noqa: BLE001
            continue
    if units:
        return normalize_gene_ids(_merge_adatas(units))
    return None


def combine_adatas(adatas: Sequence, cancer_labels: Sequence[str], sample_labels: Optional[Sequence[Sequence[str]]] = None,
                   gene_space: Optional[Sequence[str]] = None) -> "object":
    """把多癌种 AnnData 合并成一个图谱（按共同基因空间对齐，附带 cancer/sample 标签）。"""
    ad = _anndata()
    parts = []
    for i, adata in enumerate(adatas):
        a = adata.copy()
        a.obs["cancer"] = cancer_labels[i]
        if sample_labels is not None:
            a.obs["sample"] = list(sample_labels[i]) if len(sample_labels[i]) == a.n_obs else "%s_sample" % cancer_labels[i]
        parts.append(a)
    if gene_space is not None:
        genes = [str(g) for g in gene_space]
        parts = [a[:, [g for g in genes if g in a.var_names]].copy() for a in parts]
    merged = ad.concat(parts, join="inner", label="batch", keys=list(cancer_labels), index_unique="-")
    merged.var_names_make_unique()
    return merged


def gene_space_intersection(adatas: Sequence) -> List[str]:
    """多癌种 AnnData 的公共基因（保证跨癌种组成向量处在同一基因空间）。"""
    common: Optional[set] = None
    for a in adatas:
        genes = set(str(g) for g in a.var_names)
        common = genes if common is None else (common & genes)
    return sorted(common or [])


# --------------------------------------------------------------------------- 质控与降维


def _dense(adata, genes: Optional[Sequence[str]] = None, max_genes: int = 4000,
           include: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """取（子集）稠密矩阵，基因×细胞顺序返回，控制内存占用。

    genes 给定时只取这些基因；否则取方差最大的 max_genes 个，并强制并入 include（标记基因），
    避免高变基因筛选把关键标志基因筛掉。
    """
    var_names = [str(g) for g in adata.var_names]
    if genes is not None:
        wanted = set(str(g) for g in genes)
        idx = [i for i, g in enumerate(var_names) if g in wanted]
        names = [var_names[i] for i in idx]
    else:
        X = adata.X
        means = np.asarray(X.mean(axis=0)).ravel()
        second = np.asarray(X.power(2).mean(axis=0)).ravel() if sp.issparse(X) else np.asarray((X ** 2).mean(axis=0)).ravel()
        order = np.argsort(second - means ** 2)[::-1][:max_genes]
        keep = set(int(i) for i in order)
        if include:
            wanted = set(str(g) for g in include)
            keep |= {i for i, g in enumerate(var_names) if g in wanted}
        idx = sorted(keep)
        names = [var_names[i] for i in idx]
    sub = adata.X[:, idx]
    dense = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    return np.asarray(dense, dtype=float), names


def qc_filter(adata, min_genes: int = 200, max_genes: int = 6000, min_counts: float = 500,
              max_pct_mt: float = 20.0, min_cells: int = 3) -> Tuple["object", pd.DataFrame, pd.DataFrame]:
    """细胞级与基因级质控（不依赖 scanpy），返回 (过滤后 AnnData, 质控前指标, 质控后指标)。"""
    def metrics(a):
        X = a.X
        n_genes = np.asarray((X > 0).sum(axis=1)).ravel()
        total = np.asarray(X.sum(axis=1)).ravel()
        names = pd.Index([str(v).upper() for v in a.var_names])
        mt = names.str.startswith("MT-")
        pct_mt = np.asarray(X[:, mt].sum(axis=1)).ravel() / np.maximum(total, 1) * 100 if mt.any() else np.zeros(a.n_obs)
        return pd.DataFrame({"n_genes": n_genes, "total_counts": total, "pct_mt": pct_mt}, index=a.obs_names)

    before = metrics(adata)
    keep = ((before["n_genes"] >= min_genes) & (before["n_genes"] <= max_genes)
            & (before["total_counts"] >= min_counts) & (before["pct_mt"] <= max_pct_mt))
    out = adata[keep.values].copy()
    if out.n_obs == 0:
        return out, before, before.iloc[:0]
    n_cells = np.asarray((out.X > 0).sum(axis=0)).ravel()
    out = out[:, n_cells >= min_cells].copy()
    return out, before, metrics(out)


def normalize_log(adata, target_sum: float = 1e4) -> "object":
    """按住家基因总量归一化后 log1p，并把原始 counts 存入 layers['counts']。"""
    adata.layers["counts"] = adata.X.copy()
    X = adata.X
    sparse = sp.issparse(X)
    total = np.asarray(X.sum(axis=1)).ravel() if sparse else np.asarray(X.sum(axis=1)).ravel()
    scale = np.divide(target_sum, np.maximum(total, 1e-9), dtype=float)
    if sparse:
        mat = sp.diags(scale).dot(X.tocsr())
        mat.data = np.log1p(mat.data)
        adata.X = mat.astype("float32")
    else:
        adata.X = np.log1p(np.asarray(X, dtype=float) * scale[:, None])
    return adata


def compute_pca(adata, n_pcs: int = 30, max_genes: int = 2000, seed: int = 0) -> "object":
    """在变异最大的基因上做 PCA（sklearn 实现，不依赖 scanpy）。"""
    from sklearn.decomposition import PCA

    matrix, names = _dense(adata, max_genes=max_genes)
    matrix = matrix - matrix.mean(axis=0)
    sd = matrix.std(axis=0)
    keep = sd > 0
    matrix = matrix[:, keep]
    n_comp = int(max(2, min(n_pcs, matrix.shape[1] - 1, matrix.shape[0] - 1)))
    pcs = PCA(n_components=n_comp, random_state=seed).fit_transform(matrix)
    adata.obsm["X_pca"] = pcs
    adata.uns["pca_genes"] = [names[i] for i in np.flatnonzero(keep)]
    adata.obsm["X_emb"] = pcs
    return adata


def integrate(adata, batch_key: str = "cancer", method: str = "harmony",
              n_pcs: int = 30, seed: int = 0, logger=None) -> Dict[str, str]:
    """跨癌种批次整合；返回 {"method": 实际使用的方法, "note": 说明}。

    harmony / scvi 均为可选依赖：导入失败时退化为 PCA 嵌入并记录原因，保证流程可跑通。
    """
    method = (method or "pca").lower()
    if "X_pca" not in adata.obsm:
        compute_pca(adata, n_pcs=n_pcs, seed=seed)
    pcs = np.asarray(adata.obsm["X_pca"])

    if method == "harmony":
        try:
            import harmonypy
            meta = adata.obs[[batch_key]].astype(str)
            ho = harmonypy.run_harmony(pcs, meta, [batch_key], random_state=seed)
            adata.obsm["X_emb"] = np.asarray(ho.Z_corr).T
            return {"method": "harmony", "note": "harmonypy %s" % getattr(harmonypy, "__version__", "ok")}
        except Exception as exc:  # noqa: BLE001 - 缺依赖或数值失败都退化为 PCA
            if logger:
                logger.warning("harmony 整合不可用（%s），退化为 PCA 嵌入", exc)
            adata.obsm["X_emb"] = pcs
            return {"method": "pca_fallback", "note": "harmony 不可用: %s" % str(exc)[:120]}

    if method == "scvi":
        try:
            import scvi
            scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
            model = scvi.model.SCVI(adata, n_latent=min(n_pcs, 30))
            model.train(early_stopping=True)
            adata.obsm["X_emb"] = model.get_latent_representation()
            return {"method": "scvi", "note": "scvi-tools %s" % getattr(scvi, "__version__", "ok")}
        except Exception as exc:  # noqa: BLE001
            if logger:
                logger.warning("scVI 整合不可用（%s），退化为 PCA 嵌入", exc)
            adata.obsm["X_emb"] = pcs
            return {"method": "pca_fallback", "note": "scvi 不可用: %s" % str(exc)[:120]}

    adata.obsm["X_emb"] = pcs
    return {"method": "pca", "note": "未做批次校正，仅 PCA（用于小规模调试或对照）"}


# --------------------------------------------------------------------------- 批次混淆指标


def batch_confounding_metrics(emb, batches: Sequence[str], n_neighbors: int = 30) -> Dict[str, float]:
    """癌种批次混淆指标。

    same_batch_nn_fraction : 每个细胞近邻中与自己同批次的平均比例（越低越混合得好）；
    expected_baseline      : 按批次占比计算的随机期望（批次不平衡时的对照值）；
    lisi_entropy_mean      : 邻域批次分布的平均香农熵（iLISI 近似）；
    ilisi_normalized       : 熵 / log(批次数)，1 表示完全混合，0 表示完全分离。
    """
    from sklearn.neighbors import NearestNeighbors

    emb = np.asarray(emb, dtype=float)
    batches = np.asarray([str(b) for b in batches])
    codes = pd.Categorical(batches).codes
    n_batches = int(codes.max() + 1) if len(codes) else 0
    if n_batches < 2 or len(emb) < 3:
        return {"same_batch_nn_fraction": float("nan"), "expected_baseline": float("nan"),
                "lisi_entropy_mean": float("nan"), "ilisi_normalized": float("nan"),
                "n_batches": n_batches, "n_cells": int(len(emb))}

    k = min(int(n_neighbors) + 1, len(emb))
    _, idx = NearestNeighbors(n_neighbors=k).fit(emb).kneighbors(emb)
    neigh = idx[:, 1:]
    same = (codes[neigh] == codes[:, None]).mean(axis=1)

    entropy = []
    for row in neigh:
        counts = np.bincount(codes[row], minlength=n_batches)
        p = counts[counts > 0] / counts.sum()
        entropy.append(-(p * np.log(p)).sum())
    ent = float(np.mean(entropy)) if entropy else float("nan")
    expected = float(pd.Series(codes).value_counts(normalize=True).max())
    return {
        "same_batch_nn_fraction": float(same.mean()),
        "expected_baseline": expected,
        "lisi_entropy_mean": ent,
        "ilisi_normalized": float(ent / np.log(n_batches)) if ent == ent and n_batches > 1 else float("nan"),
        "n_batches": n_batches,
        "n_cells": int(len(emb)),
    }


def kbet_acceptance(emb, batches: Sequence[str], k: int = 50, n_samples: int = 200,
                    seed: int = 0) -> Dict[str, float]:
    """kBET 近似：随机抽取细胞的邻域，用卡方检验判断批次分布是否偏离全局分布。"""
    from scipy import stats
    from sklearn.neighbors import NearestNeighbors

    emb = np.asarray(emb, dtype=float)
    codes = pd.Categorical([str(b) for b in batches]).codes
    n_batches = int(codes.max() + 1) if len(codes) else 0
    if n_batches < 2 or len(emb) < k:
        return {"kbet_acceptance_rate": float("nan"), "kbet_chi2_mean": float("nan")}
    global_p = np.bincount(codes, minlength=n_batches) / len(codes)
    _, idx = NearestNeighbors(n_neighbors=min(k, len(emb))).fit(emb).kneighbors(emb)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(emb), size=min(n_samples, len(emb)), replace=False)
    chi2s, accepted = [], 0
    for i in picks:
        observed = np.bincount(codes[idx[i]], minlength=n_batches)
        if observed.sum() == 0:
            continue
        expected = global_p * observed.sum()
        mask = expected > 0
        chi2 = float(((observed[mask] - expected[mask]) ** 2 / expected[mask]).sum())
        chi2s.append(chi2)
        if stats.chi2.sf(chi2, df=max(int(mask.sum()) - 1, 1)) > 0.05:
            accepted += 1
    return {"kbet_acceptance_rate": accepted / max(len(chi2s), 1),
            "kbet_chi2_mean": float(np.mean(chi2s)) if chi2s else float("nan")}


# --------------------------------------------------------------------------- 注释


def score_signatures(adata, gene_sets: Optional[Dict[str, List[str]]] = None,
                     min_genes: int = 3, prefix: str = "score_", seed: int = 0,
                     prefer_scanpy: bool = False) -> pd.DataFrame:
    """基因集打分；prefer_scanpy=True 且 scanpy 可用时走 sc.tl.score_genes。

    两种实现都在观测×基因集层面产出同样的表，便于不同环境下的结果对照。
    """
    gene_sets = gene_sets or ann.STATE_SIGNATURES
    if prefer_scanpy:
        try:
            sc = _scanpy()
            out = {}
            for name, genes in gene_sets.items():
                present = [g for g in genes if g in adata.var_names]
                if len(present) < min_genes:
                    continue
                key = prefix + name
                sc.tl.score_genes(adata, present, score_name=key, random_state=seed)
                out[name] = np.asarray(adata.obs[key].values)
            if out:
                return pd.DataFrame(out, index=adata.obs_names)
        except Exception:  # noqa: BLE001 - scanpy 不可用时静默回退
            pass
    markers = sorted({str(g) for genes in gene_sets.values() for g in genes})
    matrix, names = _dense(adata, max_genes=min(4000, adata.n_vars), include=markers)
    df = pd.DataFrame(matrix.T, index=names, columns=list(adata.obs_names))
    # 显式传 genes，避免 基因数 < 细胞数 时被误判为 细胞×基因 布局
    scores = ann.score_gene_sets(df, genes=names, gene_sets=gene_sets, min_genes=min_genes, seed=seed)
    scores.index = adata.obs_names
    return scores


def annotate(adata, markers: Optional[Dict[str, List[str]]] = None,
             gene_sets: Optional[Dict[str, List[str]]] = None,
             min_margin: float = 0.05, min_genes: int = 3) -> pd.DataFrame:
    """给 AnnData 写入 lineage / state 两列注释，返回谱系打分表。"""
    lineage_scores = score_signatures(adata, markers or ann.LINEAGE_MARKERS, min_genes=min_genes)
    lineage = ann.annotate_lineage(lineage_scores, min_margin=min_margin)
    adata.obs["lineage"] = lineage["lineage"].reindex(adata.obs_names).values
    adata.obs["lineage_margin"] = lineage["lineage_margin"].reindex(adata.obs_names).values

    state_scores = score_signatures(adata, gene_sets or ann.STATE_SIGNATURES, min_genes=min_genes)
    if not state_scores.empty:
        adata.obs["state"] = ann.assign_states(state_scores).reindex(adata.obs_names).values
        adata.obsm["state_scores"] = state_scores.reindex(adata.obs_names).values
        adata.uns["state_names"] = list(state_scores.columns)
    return lineage_scores


# --------------------------------------------------------------------------- 汇总


def atlas_summary(adata, cancer_key: str = "cancer", lineage_key: str = "lineage",
                  state_key: Optional[str] = "state") -> pd.DataFrame:
    """每个癌种的细胞数、谱系数、主要状态与混合度，用于覆盖度报告。"""
    rows = []
    for cancer, sub in adata.obs.groupby(cancer_key):
        lineage_counts = sub[lineage_key].value_counts() if lineage_key in sub.columns else pd.Series(dtype=int)
        row = {"cancer": cancer, "n_cells": int(len(sub)),
               "n_lineages": int(lineage_counts.size),
               "top_lineage": str(lineage_counts.index[0]) if lineage_counts.size else "Unknown"}
        if state_key and state_key in sub.columns:
            comp = sub[state_key].value_counts(normalize=True)
            row["n_states"] = int(comp.size)
            row["top_state"] = comp.index[0]
            row["top_state_fraction"] = float(comp.iloc[0])
            row["effective_states"] = ann.effective_state_number(comp.values)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_cells", ascending=False).reset_index(drop=True)


def cancer_state_matrix(adata, cancer_key: str = "cancer", state_key: str = "state") -> pd.DataFrame:
    """癌种×细胞状态 比例矩阵（跨癌种组成比较的输入）。"""
    return ann.state_composition(adata.obs, cancer_key, state_key)


def pseudobulk(adata, group_key: str = "cancer", min_cells: int = 20) -> pd.DataFrame:
    """按分组求平均表达（基因×组），跨癌种通路/通讯比较的低噪声输入。"""
    X = adata.X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    df = pd.DataFrame(X.T, index=[str(g) for g in adata.var_names])
    out = {}
    for key, idx in adata.obs.groupby(group_key).groups.items():
        if len(idx) < min_cells:
            continue
        out[key] = df.iloc[:, np.asarray(idx)].mean(axis=1)
    return pd.DataFrame(out)
