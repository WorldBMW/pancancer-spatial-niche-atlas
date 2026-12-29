"""公开数据集清单管理：核对本地状态、静态校验记录、统计癌种覆盖度。

数据集清单字段约定（configs/datasets.yaml 中每条 dataset）::

    id:                  唯一标识，落盘目录名
    role:                scrna | spatial_visium | spatial_visium_large | spatial_cosmx | spatial_xenium
                         | bulk_training | bulk_clinical | bulk_validation | icb | icb_optional | manual
    cancer:              癌种缩写（跨癌种比较的分组键）
    platform:            scrna | visium | cosmx | xenium | bulk_rnaseq | clinical
    source:              geo | geo_matrix | gdc | gdc_clinical | cbioportal_api | url | manual
    accession / projects GSE 号 / TCGA 项目号 / cBioPortal study id
    files:               直接 URL 列表（source=url 时使用）
    include / exclude:   GEO 补充文件的正则过滤
    max_mb:              单文件体积上限
    verified:            最近一次真实核验结果
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from ..io_utils import human_bytes

SOURCES = ("geo", "geo_matrix", "gdc", "gdc_clinical", "cbioportal_api", "url", "manual")
ROLES = ("scrna", "spatial_visium", "spatial_visium_large", "spatial_cosmx", "spatial_xenium",
         "bulk_training", "bulk_clinical", "bulk_validation", "icb", "icb_optional", "manual")


def local_path(rec: Dict, raw_dir: Path) -> Path:
    """记录对应的本地目录。"""
    return Path(raw_dir) / rec["id"]


def status(rec: Dict, raw_dir: Path) -> Dict:
    """检查本地已有文件；返回 dict(status, n_files, size, dir)。"""
    d = local_path(rec, raw_dir)
    files: List[Path] = sorted(p for p in d.glob("*") if p.is_file() and not p.name.endswith(".part")) if d.exists() else []
    total = sum(p.stat().st_size for p in files)
    if not files:
        return {"dataset": rec["id"], "role": rec.get("role"), "cancer": rec.get("cancer"),
                "status": "missing", "n_files": 0, "size": "0B", "dir": str(d)}
    return {"dataset": rec["id"], "role": rec.get("role"), "cancer": rec.get("cancer"),
            "status": "present", "n_files": len(files), "size": human_bytes(total), "dir": str(d)}


def plan(records: List[Dict], raw_dir: Path) -> List[Dict]:
    return [status(rec, raw_dir) for rec in records]


def verify_record(rec: Dict) -> Optional[str]:
    """静态校验清单字段，返回错误说明或 None。"""
    for key in ("id", "role", "source"):
        if not rec.get(key):
            return "missing field: %s" % key
    source = rec["source"]
    if source not in SOURCES:
        return "unknown source: %s" % source
    if source in ("geo", "geo_matrix") and not rec.get("accession"):
        return "geo source requires accession"
    if source in ("url",) and not rec.get("files"):
        return "url source requires files"
    if source in ("gdc", "gdc_clinical") and not (rec.get("projects") or rec.get("project") or rec.get("accession")):
        return "gdc source requires projects/project/accession"
    if source == "cbioportal_api" and not (rec.get("accession") and rec.get("profile")):
        return "cbioportal_api source requires accession + profile"
    return None


def cancer_coverage(records: List[Dict]) -> Dict[str, Dict[str, int]]:
    """统计每个癌种在各类角色下的数据集数量，用于报告数据覆盖度。"""
    out: Dict[str, Dict[str, int]] = {}
    for rec in records:
        cancer = rec.get("cancer") or "UNKNOWN"
        role = rec.get("role") or "unknown"
        bucket = out.setdefault(cancer, {})
        bucket[role] = bucket.get(role, 0) + 1
        bucket["total"] = bucket.get("total", 0) + 1
    return out


def role_counts(records: List[Dict]) -> Counter:
    return Counter(rec.get("role") for rec in records)


def platform_counts(records: List[Dict]) -> Counter:
    return Counter(rec.get("platform") for rec in records)


def spatial_platforms(records: List[Dict]) -> Dict[str, List[str]]:
    """按空间平台归组数据集 id，检查 Visium/CosMx/Xenium 是否齐备。"""
    out: Dict[str, List[str]] = {}
    for rec in records:
        platform = rec.get("platform")
        if platform in ("visium", "cosmx", "xenium"):
            out.setdefault(platform, []).append(rec["id"])
    return out


def coverage_report(records: List[Dict]) -> Dict:
    """汇总可写入 README / run json 的数据覆盖度报告。"""
    cancers = sorted({rec.get("cancer") for rec in records if rec.get("cancer") not in (None, "PANCAN")})
    return {
        "n_datasets": len(records),
        "n_cancers_with_data": len(cancers),
        "cancers": cancers,
        "role_counts": dict(role_counts(records)),
        "platform_counts": dict(platform_counts(records)),
        "spatial_platforms": spatial_platforms(records),
        "per_cancer": cancer_coverage(records),
        "unverified": [rec["id"] for rec in records if not rec.get("verified")],
    }
