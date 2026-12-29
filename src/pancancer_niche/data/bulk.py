"""bulk 转录组加载与处理：GEO series matrix、GDC STAR counts、ICB 队列标签、基因集打分。

所有函数只依赖 numpy/pandas/scipy，便于在任意阶段单独调用，不引入扫描类重型依赖。
"""

from __future__ import annotations

import gzip
import io
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- 通用读取


def normalize_gene_symbol(gene: str) -> str:
    """统一基因名：去掉 Ensembl 版本号后缀、去空白、转大写。"""
    text = str(gene).strip().strip('"')
    if text.startswith("ENSG") and "." in text:
        text = text.split(".")[0]
    return text.upper()


def _sniff_separator(path, compression: Optional[str]) -> str:
    """从首行推断分隔符：优先 tab，其次逗号，最后空白（部分 GEO 矩阵为空格分隔）。"""
    opener = gzip.open if compression == "gzip" else open
    try:
        with opener(str(path), "rt", encoding="utf-8", errors="ignore") as fh:
            sample = fh.readline()[:4000]
    except Exception:
        return "\t"
    for cand in ("\t", ","):
        if sample.count(cand) >= 3:
            return cand
    if sample.count(" ") >= 3:
        return r"\s+"
    return "\t"


def read_expression_table(path, sep: Optional[str] = None, index_col: int = 0,
                          max_rows: Optional[int] = None,
                          usecols: Optional[list] = None) -> pd.DataFrame:
    """读取表达表：支持 tsv/csv（可 gz）与 xlsx，自动嗅探分隔符，返回数值矩阵。

    对纯数值矩阵按 float32 直接读入，避免 object→float64 的内存翻倍（超宽单细胞矩阵
    否则会触发 C 解析器 OOM）；含注释列的表回退到默认读取 + 数值化。

    usecols：仅读取指定列名（index 列自动保留），用于超宽矩阵的读时早采样以控制峰值内存。
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, index_col=index_col, nrows=max_rows, engine="openpyxl")
    else:
        compression = "gzip" if path.name.endswith(".gz") else None
        if sep is None:
            sep = _sniff_separator(path, compression)
        # 先读表头拿到数据列
        head = pd.read_csv(path, sep=sep, index_col=index_col, compression=compression, nrows=0)
        dtype_map = {c: "float32" for c in head.columns}
        keep = set(usecols) if usecols is not None else None
        df = None
        if keep is not None:
            # 超宽矩阵早采样：分块读取后按列名取子集。
            # 注意：绝不能把 usecols(按名) 与 index_col(按位) 同时传给 read_csv，
            # 否则 pandas 会把选中的首个数据列误作索引、丢掉真正的基因名列。
            try:
                chunks = []
                reader = pd.read_csv(path, sep=sep, index_col=index_col, compression=compression,
                                     low_memory=False, chunksize=500, dtype=dtype_map)
                for ch in reader:
                    chunks.append(ch.loc[:, ch.columns.isin(keep)])
                df = pd.concat(chunks, axis=0)
                if max_rows is not None:
                    df = df.iloc[:max_rows]
            except Exception:  # noqa: BLE001
                df = None
        else:
            # 依次尝试：一次性 float32 读取 → 分块读取（降低 C 解析器 tokenize 峰值内存）→ 默认读取
            for attempt in ("full", "chunked", "plain"):
                try:
                    kw = dict(sep=sep, index_col=index_col, compression=compression, low_memory=False)
                    if attempt == "full":
                        df = pd.read_csv(path, nrows=max_rows, dtype=dtype_map, **kw)
                    elif attempt == "chunked":
                        chunks = []
                        reader = pd.read_csv(path, chunksize=2000, dtype=dtype_map, **kw)
                        for ch in reader:
                            chunks.append(ch)
                        df = pd.concat(chunks, axis=0)
                        if max_rows is not None:
                            df = df.iloc[:max_rows]
                    else:
                        df = pd.read_csv(path, nrows=max_rows, **kw)
                    break
                except Exception:  # noqa: BLE001 - 该策略失败则尝试下一种
                    df = None
                    continue
        if df is None:
            raise RuntimeError("failed to read expression table: %s" % path)
    numeric = df.apply(pd.to_numeric, errors="coerce")
    # 全为 NaN 的列多为注释列，直接丢弃
    numeric = numeric.loc[:, numeric.notna().any(axis=0)]
    return numeric


def read_series_matrix(path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """读取 GEO series matrix，返回 (基因×样本表达矩阵, 样本表型表)。

    series matrix 以 ``!`` 开头的行是元数据，两个 ``!series_matrix_table_*`` 之间才是表达矩阵；
    部分系列（如只提供补充矩阵的 ICB 队列）不含表达表，此时返回空矩阵 + 完整表型表。
    """
    path = Path(path)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(str(path), "rt", encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()

    rows: Dict[str, List[str]] = {}
    start = end = None
    for i, line in enumerate(lines):
        if line.startswith("!Sample_"):
            parts = [p.strip().strip('"') for p in line.split("\t")]
            key = parts[0].replace("!Sample_", "")
            values = parts[1:]
            if key in rows and len(values) == len(rows[key]):
                continue  # 同名元数据只保留第一份，避免 characteristics 列错位
            rows[key] = values
        elif line.startswith("!series_matrix_table_begin"):
            start = i
        elif line.startswith("!series_matrix_table_end"):
            end = i

    pheno = pd.DataFrame(rows)
    if start is not None:
        block = "\n".join(lines[start + 1: end if end is not None else len(lines)])
        expr = pd.read_csv(io.StringIO(block), sep="\t", index_col=0, low_memory=False)
        expr.index.name = "gene"
        expr = expr.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    else:
        expr = pd.DataFrame()

    if "geo_accession" in pheno.columns:
        pheno.index = pheno["geo_accession"].astype(str)
    elif not expr.empty:
        pheno.index = [str(c) for c in expr.columns]
    if not expr.empty and not pheno.empty:
        common = [c for c in expr.columns.astype(str) if c in set(pheno.index)]
        expr = expr[[c for c in expr.columns if str(c) in set(common)]]
        pheno = pheno.loc[common]
    return expr, pheno


def pick_column(pheno: pd.DataFrame, pattern: str, default: Optional[str] = None) -> Optional[str]:
    """按正则找第一个匹配且有值的表型列名。"""
    for col in pheno.columns:
        if re.search(pattern, col, re.I) and pheno[col].notna().any():
            return col
    return default


def select_samples(expr: pd.DataFrame, pheno: pd.DataFrame,
                   pattern: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按表型字段正则筛选样本（如 TNBC 或某个治疗组）；无匹配时原样返回。"""
    keep = pd.Series(False, index=pheno.index)
    for col in pheno.columns:
        if pheno[col].dtype != object:
            continue
        keep = keep | pheno[col].astype(str).str.contains(pattern, case=False, na=False)
    if keep.sum() == 0:
        return expr, pheno
    samples = [s for s in pheno.index[keep] if s in set(expr.columns)]
    return expr[samples], pheno.loc[samples]


# --------------------------------------------------------------------------- 归一化


def log2_transform(expr: pd.DataFrame, threshold: float = 50.0) -> pd.DataFrame:
    """最大值很大说明是线性尺度（counts/TPM），取 log2(x+1)。"""
    if expr.empty:
        return expr
    values = expr.values.astype(float)
    if np.nanmax(values) > threshold:
        return np.log2(expr + 1.0)
    return expr


def collapse_duplicate_symbols(expr: pd.DataFrame) -> pd.DataFrame:
    """同一基因符号多行时保留平均表达最高的一行。"""
    if expr.index.is_unique:
        return expr
    order = expr.mean(axis=1).sort_values(ascending=False)
    keep = ~pd.Index(order.index).duplicated()
    return expr.loc[np.sort(order.index[keep])]


def harmonize_gene_index(expr: pd.DataFrame) -> pd.DataFrame:
    """基因名规范到统一命名空间（大写、去版本号），重复行按均值合并。"""
    idx = [normalize_gene_symbol(g) for g in expr.index]
    out = expr.copy()
    out.index = idx
    if out.index.is_unique:
        return out
    return out.groupby(level=0).mean()


def _read_id_map(path) -> Dict[str, str]:
    """读取预生成的 id→symbol 映射表（列 id, symbol）；文件缺失返回空字典。"""
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p, sep="\t")
    return {str(r["id"]): str(r["symbol"]) for _, r in df.iterrows()}


def map_gene_index_to_symbols(expr: pd.DataFrame, map_dir=None) -> pd.DataFrame:
    """检测 Ensembl(ENSG...) / Entrez(纯数字) 索引并转换为基因符号；已是符号则原样返回。

    映射表来自 ``map_dir``（默认 ``data/raw/_gene_id_map``）下的
    ``ensembl2symbol.tsv`` / ``entrez2symbol.tsv``（列 id, symbol），由
    ``results/logs/build_gene_map.py`` 用 mygene.info 预先生成。未映射的行保留原 ID，
    不影响下游按符号匹配的评分（只是不参与）。
    """
    if expr.empty:
        return expr
    base = Path(map_dir) if map_dir else Path("data/raw/_gene_id_map")
    idx = [str(g) for g in expr.index]
    sample = [g for g in idx[:30] if g]
    is_ens = bool(sample) and all(g.upper().startswith("ENSG") for g in sample)
    is_ent = bool(sample) and all(g.isdigit() for g in sample)
    if not (is_ens or is_ent):
        return expr
    if is_ens:
        mp = _read_id_map(base / "ensembl2symbol.tsv")
        mapped = [mp.get(g.split(".")[0].upper()) for g in idx]
    else:
        mp = _read_id_map(base / "entrez2symbol.tsv")
        mapped = [mp.get(g) for g in idx]
    out = expr.copy()
    out.index = [mapped[i] if mapped[i] is not None else idx[i] for i in range(len(idx))]
    return out


def intersect_genes(matrices: Iterable[pd.DataFrame]) -> List[str]:
    """多个矩阵的公共基因（用于跨癌种评分时的统一基因空间）。"""
    common: Optional[set] = None
    for mat in matrices:
        genes = set(normalize_gene_symbol(g) for g in mat.index)
        common = genes if common is None else (common & genes)
    return sorted(common or [])


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """列间分位数归一化（跨平台合并时压平分布差异）。"""
    ranks = df.rank(method="average")
    mean_sorted = np.sort(df.values, axis=0).mean(axis=1)
    idx = np.argsort(ranks.values, axis=0)
    out = np.empty_like(df.values, dtype=float)
    for j in range(df.shape[1]):
        out[idx[:, j], j] = mean_sorted
    return pd.DataFrame(out, index=df.index, columns=df.columns)


# --------------------------------------------------------------------------- TCGA / GDC


def load_gdc_star_counts(paths: Iterable, gene_type: str = "protein_coding",
                         value_col: str = "tpm_unstranded") -> pd.DataFrame:
    """合并 GDC STAR-Counts 单样本文件（默认 tpm_unstranded），返回 基因×样本 矩阵。"""
    frames = []
    for path in paths:
        path = Path(path)
        compression = "gzip" if path.suffix == ".gz" else None
        try:
            df = pd.read_csv(path, sep="\t", comment="#", compression=compression)
        except Exception:  # noqa: BLE001 - 非 STAR-Counts 文件直接跳过
            continue
        need = {"gene_name", "gene_type", value_col}
        if not need.issubset(df.columns):
            continue
        if gene_type:
            df = df[df["gene_type"] == gene_type]
        series = df.groupby("gene_name")[value_col].max()
        series.name = path.name.split(".")[0]
        frames.append(series)
    if not frames:
        raise ValueError("没有可用的 STAR-Counts 文件")
    return pd.concat(frames, axis=1)


def apply_file_case_map(expr: pd.DataFrame, map_path) -> pd.DataFrame:
    """把 uuid 列名换成 patient_id，并按 patient 去重（同一患者多张切片取均值）。

    表达矩阵列名来自 load_gdc_star_counts：path.name.split(".")[0]，即 file_name 的 uuid 前缀；
    GDC 的 file_id 与 file_name 是两个不同 uuid，所以映射键必须用 file_name 前缀（缺该列时回退 file_id）。
    """
    map_path = Path(map_path)
    if not map_path.exists():
        return expr
    amap = pd.read_csv(map_path, sep="\t")
    key_col = "file_name" if "file_name" in amap.columns else "file_id"
    id2patient = {str(r[key_col]).split(".")[0]: str(r["patient_id"]) for _, r in amap.iterrows()}
    renamed = expr.copy()
    renamed.columns = [id2patient.get(str(c).split(".")[0], str(c)) for c in renamed.columns]
    if renamed.columns.duplicated().any():
        renamed = renamed.T.groupby(level=0).mean().T
    return renamed


# --------------------------------------------------------------------------- 基因集打分

# 泛癌通用程序（免疫/基质/增殖），用于快速打分与 ICB 基线对照
BUILTIN_SIGNATURES: Dict[str, List[str]] = {
    "CD8_T": ["CD8A", "CD8B", "GZMK", "CD3D", "CD3E"],
    "EXHAUSTED_CD8": ["PDCD1", "HAVCR2", "LAG3", "TOX", "TIGIT", "CXCL13", "CTLA4"],
    "TREG": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18", "IKZF2"],
    "IFN_GAMMA": ["IFNG", "CXCL9", "CXCL10", "IDO1", "STAT1", "HLA-DRA"],
    "MYELOID_SUPPRESSIVE": ["SPP1", "TREM2", "APOE", "C1QA", "MMP9", "GPNMB"],
    "MYCAF": ["ACTA2", "TAGLN", "MYL9", "CNN1", "TPM2"],
    "ECMCAF": ["COL1A1", "COL3A1", "COL5A1", "FN1", "POSTN", "LUM"],
    "TGF_BETA": ["TGFB1", "TGFBR1", "TGFBR2", "SERPINE1", "JUNB", "SKIL"],
    "HYPOXIA": ["VEGFA", "SLC2A1", "LDHA", "PGK1", "HIF1A", "ADM"],
    "ANGIOGENESIS": ["VEGFA", "KDR", "ESM1", "PECAM1", "ANGPT2", "VWF"],
    "ECM_REMODEL": ["COL1A1", "COL1A2", "FN1", "MMP2", "MMP14", "LOX", "SPARC"],
    "PROLIFERATION": ["MKI67", "TOP2A", "CCNB1", "BIRC5", "UBE2C"],
    "TLS": ["CXCL13", "CCL19", "CCL21", "LTB", "CR2", "MS4A1"],
    "CHECKPOINT": ["CD274", "PDCD1LG2", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "PDCD1"],
    "ANTIGEN_PRESENTATION": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB9"],
}


def load_gmt(path) -> Dict[str, List[str]]:
    """读取 .gmt 基因集文件（MSigDB 格式）。"""
    sets: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def ssgsea_score(expr: pd.DataFrame, gene_sets: Dict[str, List[str]],
                 min_overlap: int = 3) -> pd.DataFrame:
    """简化 ssGSEA：对每个样本按表达排序，计算基因集成员的秩和 z 分数。

    返回 样本×基因集 打分矩阵（跨样本 z 标准化），可直接用于组间比较或作为 Cox 协变量。
    """
    if expr.empty:
        return pd.DataFrame(index=expr.columns)
    ranks = expr.rank(axis=0, method="average")
    n = max(expr.shape[0], 1)
    scores: Dict[str, np.ndarray] = {}
    for name, genes in gene_sets.items():
        present = [g for g in genes if g in ranks.index]
        if len(present) < min_overlap:
            continue
        sub = ranks.loc[present]
        scores[name] = ((sub.mean(axis=0) / n - 0.5) * 2.0).values
    if not scores:
        return pd.DataFrame(index=expr.columns)
    out = pd.DataFrame(scores, index=expr.columns)
    sd = out.std(ddof=0).replace(0, np.nan)
    return (out - out.mean()) / sd


# --------------------------------------------------------------------------- 生存与响应标签


def extract_survival(pheno: pd.DataFrame) -> pd.DataFrame:
    """从 GEO/TCGA 表型里抽取 OS 时间/事件、DFS、年龄、分期等字段。"""
    out = pd.DataFrame(index=pheno.index)
    col_map = {
        "os_time": r"(os|overall)[_ .]*(time|months|days|年份|时间)",
        "os_event": r"(os|overall)[_ .]*(event|status|censor|death)",
        "dfs_time": r"(dfs|rfs|relapse|recurrence|disease.free)[_ .]*(time|months|days)",
        "dfs_event": r"(dfs|rfs|relapse|recurrence|disease.free)[_ .]*(event|status)",
        "pfs_time": r"(pfs|progression.free)[_ .]*(time|months|days)",
        "age": r"^age|age at diagnosis",
        "stage": r"stage|tnm",
        "grade": r"grade",
    }
    for target, pattern in col_map.items():
        col = pick_column(pheno, pattern)
        if col is None:
            continue
        series = pheno[col].astype(str)
        if target.endswith("_event"):
            out[target] = series.str.contains(r"1|yes|dead|death|recurren|relapse|progress|event",
                                              case=False, na=False).astype(int)
        elif target.endswith("_time"):
            out[target] = pd.to_numeric(series.str.extract(r"([\d.]+)")[0], errors="coerce")
        elif target == "age":
            out[target] = pd.to_numeric(series.str.extract(r"(\d+)")[0], errors="coerce")
        else:
            out[target] = series
    return out


def extract_response(pheno: pd.DataFrame) -> pd.Series:
    """提取 ICB 响应标签（R/NR、CR/PR/SD/PD、pCR 等），返回 1=响应 0=非响应。"""
    col = pick_column(pheno, r"response|responder|benefit|pcr|recist|outcome")
    if col is None:
        return pd.Series(dtype=int)
    text = pheno[col].astype(str).str.lower()
    positive = text.str.contains(r"\b(r|responder|response|cr|pr|pcr|yes|sensitive)\b", na=False)
    negative = text.str.contains(r"\b(nr|non.responder|pd|sd|no|resistant)\b", na=False)
    label = pd.Series(np.nan, index=pheno.index, dtype=float)
    label[positive & ~negative] = 1
    label[negative & ~positive] = 0
    return label.dropna().astype(int)
