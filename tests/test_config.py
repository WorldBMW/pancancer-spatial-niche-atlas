"""单元测试：配置加载、数据集清单完整性、癌种与平台覆盖度。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pancancer_niche.config import Config  # noqa: E402
from pancancer_niche.data import registry  # noqa: E402


def test_config_loads_params():
    cfg = Config.load()
    assert cfg.get("niche.k") == 6
    assert cfg.get("crosscancer.min_cancers") == 2
    assert cfg.get("conservation.weights.cancer_coverage") > 0
    assert cfg.get("survival.horizons") == [12, 36, 60]
    assert cfg.get("project.seed") == 0


def test_dataset_records_pass_static_check():
    cfg = Config.load()
    records = cfg.dataset_records()
    assert len(records) >= 20
    for rec in records:
        assert registry.verify_record(rec) is None, rec.get("id")
        assert rec.get("verified"), "%s 缺少 verified 核验记录" % rec.get("id")


def test_cancer_coverage_at_least_eight():
    cfg = Config.load()
    report = registry.coverage_report(cfg.dataset_records())
    assert report["n_cancers_with_data"] >= 8, report["cancers"]
    assert report["role_counts"].get("scrna", 0) >= 8
    assert report["unverified"] == []


def test_spatial_platforms_cover_visium_cosmx_xenium():
    cfg = Config.load()
    platforms = registry.spatial_platforms(cfg.dataset_records())
    for name in ("visium", "cosmx", "xenium"):
        assert name in platforms and platforms[name], name


def test_select_and_projects_helpers():
    cfg = Config.load()
    scrna = cfg.select(roles=["scrna"])
    assert scrna and all(r["role"] == "scrna" for r in scrna)
    gdc = cfg.select(ids=["TCGA_PANCAN_expr"])[0]
    projects = cfg.projects_of(gdc)
    assert len(projects) >= 8 and all(p.startswith("TCGA-") for p in projects)


def test_path_helpers_point_into_project():
    cfg = Config.load()
    assert cfg.raw_dir().name == "raw"
    assert cfg.log_dir().name == "logs"
    assert str(cfg.path("data", "processed")).startswith(str(cfg.root))
