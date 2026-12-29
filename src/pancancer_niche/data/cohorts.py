"""统一的 bulk 队列加载入口：把不同来源（GEO series matrix / GDC 泛癌 / cBioPortal / ICB）规整成

``{"expr": 基因×样本 log2 表达, "pheno": 样本表型, "survival": OS/DFS 表,
   "response": ICB 标签, "cohort": 癌种标签}``
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import bulk


def _latest(raw_dir: Path, pattern: str):
    files = sorted(Path(raw_dir).glob(pattern))
    return files[-1] if files else None


def load_geo_cohort(raw_dir, dataset_id: str) -> Dict[str, pd.DataFrame]:
    """GEO 队列：series matrix 作为表达与表型来源。"""
    d = Path(raw_dir) / dataset_id
    matrix = _latest(d, "*_series_matrix.txt.gz")
    if matrix is None:
        raise FileNotFoundError("未找到 %s 的 series matrix，请先运行 01_fetch_data.py" % dataset_id)
    expr, pheno = bulk.read_series_matrix(matrix)
    expr = bulk.collapse_duplicate_symbols(bulk.log2_transform(expr))
    return {"expr": expr, "pheno": pheno,
            "survival": bulk.extract_survival(pheno),
            "response": bulk.extract_response(pheno),
            "cohort": pd.Series("UNKNOWN", index=expr.columns)}


def load_gdc_pancancer(raw_dir, dataset_id: str = "TCGA_PANCAN_expr",
                       clinical_id: str = "TCGA_PANCAN_clinical") -> Dict[str, pd.DataFrame]:
    """TCGA 泛癌队列：合并 STAR-Counts、按患者对齐临床，并给出 cohort（癌种）标签。"""
    d = Path(raw_dir) / dataset_id
    files = sorted(d.glob("*.rna_seq.augmented_star_gene_counts.tsv*"))
    if not files:
        raise FileNotFoundError("未找到 %s 的 STAR-Counts 文件" % dataset_id)
    expr = bulk.load_gdc_star_counts(files)
    expr = bulk.collapse_duplicate_symbols(np.log2(expr + 1.0))

    mapping = _latest(d, "_file_case_map.tsv")
    cohort = pd.Series("UNKNOWN", index=[str(c).split(".")[0] for c in expr.columns])
    if mapping is not None:
        amap = pd.read_csv(mapping, sep="\t")
        patient2cohort = {str(r["patient_id"]): str(r.get("cohort", "UNKNOWN")) for _, r in amap.iterrows()}
        expr = bulk.apply_file_case_map(expr, mapping)   # 列名 → patient_id（同患者多张切片取均值）
        cohort = pd.Series({str(c): patient2cohort.get(str(c), "UNKNOWN") for c in expr.columns})

    clinical = _latest(Path(raw_dir) / clinical_id, "*_clinical.tsv")
    survival = pd.DataFrame(index=expr.columns)
    pheno = pd.DataFrame(index=expr.columns)
    if clinical is not None:
        clin = pd.read_csv(clinical, sep="\t").dropna(subset=["patient_id"]).set_index("patient_id")
        clin = clin.reindex(expr.columns)
        survival = pd.DataFrame({
            "os_time": clin["os_months"].values,
            "os_event": clin["os_event"].values,
            "stage": clin.get("stage", pd.Series(index=clin.index)).values,
            "grade": clin.get("grade", pd.Series(index=clin.index)).values,
            "age": clin.get("age", pd.Series(index=clin.index)).values,
            "histology": clin.get("histology", pd.Series(index=clin.index)).values,
        }, index=expr.columns)
        pheno = survival.copy()
        if "cohort" in clin.columns:
            cohort = clin["cohort"].fillna("UNKNOWN")
    cohort = cohort.reindex(expr.columns).fillna("UNKNOWN")
    return {"expr": expr, "pheno": pheno, "survival": survival,
            "response": pd.Series(dtype=int), "cohort": cohort}


def load_cbioportal_cohort(raw_dir, dataset_id: str = "METABRIC",
                           cancer: str = "BRCA") -> Dict[str, pd.DataFrame]:
    """cBioPortal 队列：expression.tsv（基因×样本）+ clinical.tsv（病人级）。"""
    d = Path(raw_dir) / dataset_id
    expr_path = _latest(d, "*_expression.tsv")
    clin_path = _latest(d, "*_clinical.tsv")
    if expr_path is None:
        raise FileNotFoundError("未找到 %s 的 cBioPortal 表达文件" % dataset_id)
    expr = pd.read_csv(expr_path, sep="\t", index_col=0)
    expr = bulk.collapse_duplicate_symbols(bulk.log2_transform(expr, threshold=50))
    pheno = pd.read_csv(clin_path, sep="\t", index_col=0) if clin_path and clin_path.exists() else pd.DataFrame(index=expr.columns)
    survival = pd.DataFrame(index=pheno.index)
    if "OS_MONTHS" in pheno.columns:
        survival["os_time"] = pd.to_numeric(pheno["OS_MONTHS"], errors="coerce")
    if "OS_STATUS" in pheno.columns:
        status = pheno["OS_STATUS"].astype(str).str.upper()
        # cBioPortal 常见取值形如 "1:DECEASED" / "0:LIVING"
        survival["os_event"] = status.str.contains("DECEASED|DEAD").astype(int)
    if "GRADE" in pheno.columns:
        survival["grade"] = pheno["GRADE"].astype(str)
    if "TUMOR_STAGE" in pheno.columns:
        survival["stage"] = pheno["TUMOR_STAGE"].astype(str)
    return {"expr": expr, "pheno": pheno, "survival": survival,
            "response": pd.Series(dtype=int), "cohort": pd.Series(cancer, index=expr.columns)}


def _find_icb_expr_file(d: Path) -> Optional[Path]:
    """在 ICB 原始目录里找表达矩阵（排除 series_matrix / 标签表 / 下划线前缀文件）。"""
    cands = [p for p in sorted(d.glob("*"))
             if p.is_file() and "series_matrix" not in p.name and not p.name.startswith("_")
             and "labels" not in p.name.lower()
             and p.suffix.lower() in (".gz", ".txt", ".csv", ".tsv", ".xlsx", ".xls")]
    return cands[0] if cands else None


def load_icb_cohort(raw_dir, dataset_id: str) -> Dict[str, pd.DataFrame]:
    """ICB 队列：表达来自补充文件，响应标签优先用 ``*labels*.tsv``（与表达列严格对齐）。"""
    d = Path(raw_dir) / dataset_id
    map_dir = Path(raw_dir) / "_gene_id_map"
    expr_file = _find_icb_expr_file(d)
    if expr_file is None:
        raise FileNotFoundError("%s 缺少表达矩阵" % dataset_id)
    expr = bulk.read_expression_table(expr_file)
    expr.columns = [str(c) for c in expr.columns]
    expr = bulk.map_gene_index_to_symbols(expr, map_dir)
    expr = bulk.collapse_duplicate_symbols(bulk.log2_transform(expr))

    labels_file = _latest(d, "*labels*.tsv")
    if labels_file is not None:
        labels = pd.read_csv(labels_file, sep="\t", index_col=0).iloc[:, 0]
        labels.index = labels.index.astype(str)
        common = [c for c in expr.columns if c in set(labels.index)]
        if len(common) < 1:
            raise ValueError("%s 标签与表达列无交集（labels=%d, expr=%d）"
                             % (dataset_id, len(labels), expr.shape[1]))
        labels = labels.reindex(common).astype(int)
        expr = expr[common]
        return {"expr": expr, "pheno": pd.DataFrame(index=expr.columns),
                "survival": pd.DataFrame(index=expr.columns),
                "response": labels, "cohort": pd.Series("ICB", index=expr.columns)}

    matrix = _latest(d, "*_series_matrix.txt.gz")
    pheno = pd.DataFrame()
    if matrix is not None:
        _, pheno = bulk.read_series_matrix(matrix)
    response = bulk.extract_response(pheno) if not pheno.empty else pd.Series(dtype=int)
    survival = bulk.extract_survival(pheno) if not pheno.empty else pd.DataFrame()
    return {"expr": expr, "pheno": pheno, "survival": survival, "response": response,
            "cohort": pd.Series(dataset_id, index=expr.columns)}


def load_cohort(config, dataset_id: str) -> Dict[str, pd.DataFrame]:
    """根据清单里的 source 自动选择加载方式。"""
    records = {rec["id"]: rec for rec in config.dataset_records()}
    if dataset_id not in records:
        raise KeyError("清单中不存在数据集 %s" % dataset_id)
    rec = records[dataset_id]
    source = rec["source"]
    raw = config.raw_dir()
    if source == "geo_matrix":
        return load_geo_cohort(raw, dataset_id)
    if source == "geo":
        if str(rec.get("role", "")).startswith("icb"):
            return load_icb_cohort(raw, dataset_id)
        return load_geo_cohort(raw, dataset_id)
    if source == "gdc":
        return load_gdc_pancancer(raw, dataset_id)
    if source == "cbioportal_api":
        return load_cbioportal_cohort(raw, dataset_id, cancer=rec.get("cancer", "UNKNOWN"))
    raise ValueError("暂不支持自动加载 source=%s（%s）" % (source, dataset_id))


# --------------------------------------------------------------------------- 亚型推断


def expression_based_subtype(expr: pd.DataFrame, markers=("ESR1", "PGR", "ERBB2"),
                             quantile: float = 0.5) -> pd.Index:
    """按标志基因表达水平近似定义三阴性样本（三者均低于队列分位数）。

    这是表达层面的近似定义，用于缺少统一 IHC 字段的队列（如 TCGA）；
    成文时必须说明该定义方式，不能与病理 IHC 定义混用。
    """
    present = [g for g in markers if g in expr.index]
    if len(present) < 2:
        raise ValueError("队列缺少 %s，无法做表达层面近似" % "/".join(markers))
    status = expr.loc[present].apply(lambda row: row <= row.quantile(quantile))
    return expr.columns[status.all(axis=0)]


def tnbc_samples(expr: pd.DataFrame, pheno: Optional[pd.DataFrame] = None,
                 pattern: str = r"triple|tnbc|三阴", quantile: float = 0.5) -> pd.Index:
    """优先用病理/表型字段识别 TNBC；字段缺失时退化为表达层面近似（并需在正文说明）。"""
    if pheno is not None and not pheno.empty:
        keep = pd.Series(False, index=pheno.index)
        for col in pheno.columns:
            if pheno[col].dtype != object:
                continue
            keep = keep | pheno[col].astype(str).str.contains(pattern, case=False, na=False)
        hit = [s for s in pheno.index[keep] if s in set(expr.columns)]
        if hit:
            return pd.Index(hit)
    return expression_based_subtype(expr, quantile=quantile)


def cohort_sizes(cohort: pd.Series) -> pd.Series:
    """各癌种样本数，用于报告中透明说明数据量。"""
    return cohort.value_counts().sort_values(ascending=False)
