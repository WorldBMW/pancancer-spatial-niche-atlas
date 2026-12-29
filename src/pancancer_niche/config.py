"""配置加载：configs/datasets.yaml（公开数据集清单）与 configs/params.yaml（分析参数）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _expand(value: Any, root: Path) -> Any:
    """展开 ${PROJECT_ROOT} 与环境变量。"""
    if isinstance(value, str):
        value = value.replace("${PROJECT_ROOT}", str(root))
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, root) for v in value]
    return value


class Config:
    """项目配置容器。

    用法::

        cfg = Config.load()
        cfg.params["niche"]["k"]
        cfg.get("crosscancer.min_cancers", 2)
        cfg.dataset_records()             # 数据集记录列表
        cfg.select(roles=["scrna"])       # 按角色过滤
        cfg.path("data/raw", mkdir=True)  # 绝对路径
    """

    def __init__(self, params: Dict[str, Any], datasets: Dict[str, Any], root: Path):
        self.params = params
        self.datasets = datasets
        self.root = Path(root)

    @classmethod
    def load(
        cls,
        params_path: Optional[str] = None,
        datasets_path: Optional[str] = None,
        root: Optional[str] = None,
    ) -> "Config":
        root = Path(root or PROJECT_ROOT).resolve()
        params_path = Path(params_path or root / "configs" / "params.yaml")
        datasets_path = Path(datasets_path or root / "configs" / "datasets.yaml")
        with open(params_path, "r", encoding="utf-8") as fh:
            params = _expand(yaml.safe_load(fh) or {}, root)
        with open(datasets_path, "r", encoding="utf-8") as fh:
            datasets = _expand(yaml.safe_load(fh) or {}, root)
        return cls(params=params, datasets=datasets, root=root)

    # ------------------------------------------------------------------ paths
    def path(self, *parts: str, mkdir: bool = False) -> Path:
        p = self.root.joinpath(*parts)
        if mkdir:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def raw_dir(self) -> Path:
        return self.path("data", "raw", mkdir=True)

    def interim_dir(self) -> Path:
        return self.path("data", "interim", mkdir=True)

    def processed_dir(self) -> Path:
        return self.path("data", "processed", mkdir=True)

    def reference_dir(self) -> Path:
        return self.path("data", "reference", mkdir=True)

    def spatial_processed_dir(self) -> Path:
        return self.path("data", "processed", "spatial", mkdir=True)

    def atlas_processed_dir(self) -> Path:
        return self.path("data", "processed", "atlas", mkdir=True)

    def results_dir(self, kind: str = "tables") -> Path:
        return self.path("results", kind, mkdir=True)

    def log_dir(self) -> Path:
        return self.path("results", "logs", mkdir=True)

    # ------------------------------------------------------------------ access
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.params
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def dataset_records(self) -> List[Dict[str, Any]]:
        return list(self.datasets.get("datasets", []))

    def cancer_records(self) -> List[Dict[str, Any]]:
        return list(self.datasets.get("cancers", []))

    def cancer_ids(self) -> List[str]:
        return [c["id"] for c in self.cancer_records()]

    def select(self, roles=None, ids=None, cancers=None) -> List[Dict[str, Any]]:
        """按 role / id / cancer 过滤数据集记录。"""
        out = []
        for rec in self.dataset_records():
            if ids and rec.get("id") not in ids:
                continue
            if roles and rec.get("role") not in roles:
                continue
            if cancers and rec.get("cancer") not in cancers:
                continue
            out.append(rec)
        return out

    def scrna_records(self) -> List[Dict[str, Any]]:
        return [r for r in self.dataset_records() if r.get("role") == "scrna"]

    def spatial_records(self) -> List[Dict[str, Any]]:
        return [r for r in self.dataset_records() if str(r.get("role", "")).startswith("spatial")]

    def projects_of(self, rec: Dict[str, Any]) -> List[str]:
        """GDC 记录支持 projects 列表或单个 project/accession。"""
        projects = rec.get("projects")
        if projects:
            return list(projects)
        single = rec.get("project") or rec.get("accession")
        return [single] if single else []
