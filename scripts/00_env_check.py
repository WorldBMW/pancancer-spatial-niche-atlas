"""00 环境自检：Python 版本、依赖、公开数据源连通性、数据集清单完整性。

运行::

    python scripts/00_env_check.py
    python scripts/00_env_check.py --skip-network
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

REQUIRED = ["numpy", "pandas", "scipy", "sklearn", "requests", "yaml", "matplotlib", "anndata"]
OPTIONAL = ["scanpy", "harmonypy", "scvi", "squidpy", "lifelines", "h5py", "statsmodels", "torch"]

ENDPOINTS = {
    "GEO FTP": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115978/suppl/",
    "GDC API": "https://api.gdc.cancer.gov/status",
    "cBioPortal API": "https://www.cbioportal.org/api/studies/brca_metabric",
    "10x Visium": "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_1/V1_Breast_Cancer_Block_A_Section_1_spatial.tar.gz",
}


def check_modules() -> dict:
    report = {"required": {}, "optional": {}}
    for group, names in (("required", REQUIRED), ("optional", OPTIONAL)):
        for name in names:
            try:
                mod = importlib.import_module(name)
                report[group][name] = getattr(mod, "__version__", "ok")
            except Exception as exc:  # noqa: BLE001
                report[group][name] = "MISSING (%s)" % type(exc).__name__
    return report


def check_network(log) -> dict:
    from pancancer_niche.data.download import Downloader

    dl = Downloader(log, retries=1, timeout=25)
    out = {}
    for name, url in ENDPOINTS.items():
        try:
            resp = dl.session.head(url, timeout=25, allow_redirects=True)
            if resp.status_code in (403, 405):
                resp = dl.session.get(url, headers={"Range": "bytes=0-1"}, timeout=25)
            size = resp.headers.get("Content-Length")
            out[name] = "HTTP %d (%s bytes)" % (resp.status_code, size)
        except Exception as exc:  # noqa: BLE001
            out[name] = "FAIL %s" % type(exc).__name__
    return out


def check_manifest(config, log) -> dict:
    """清单完整性：字段校验、癌种覆盖、空间平台覆盖。"""
    from pancancer_niche.data.registry import coverage_report, verify_record

    records = config.dataset_records()
    problems = []
    for rec in records:
        err = verify_record(rec)
        if err:
            problems.append("%s: %s" % (rec.get("id"), err))
        if not rec.get("verified"):
            problems.append("%s: 缺少 verified 核验记录" % rec.get("id"))
    report = coverage_report(records)
    log.info("数据集 %d 个，覆盖癌种 %d 个: %s", report["n_datasets"],
             report["n_cancers_with_data"], ", ".join(report["cancers"]))
    log.info("空间平台: %s", report["spatial_platforms"])
    for plat in ("visium", "cosmx", "xenium"):
        if plat not in report["spatial_platforms"]:
            problems.append("缺少空间平台来源: %s" % plat)
    for item in problems:
        log.warning("清单问题: %s", item)
    return {"coverage": report, "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser(description="环境自检")
    ap.add_argument("--skip-network", action="store_true")
    args = ap.parse_args()

    config, log = bootstrap("00_env_check")
    log.info("Python %s", sys.version.split()[0])
    if sys.version_info < (3, 8):
        log.error("需要 Python >= 3.8（scanpy 1.9 / lifelines 0.27 的最低要求）")
        return 1

    mods = check_modules()
    for group in ("required", "optional"):
        for name, version in mods[group].items():
            log.info("  [%s] %-12s %s", group, name, version)
    missing_required = [k for k, v in mods["required"].items() if str(v).startswith("MISSING")]
    if missing_required:
        log.error("缺少必需依赖：%s → pip install -r requirements.txt", ", ".join(missing_required))

    manifest = check_manifest(config, log)
    net = {} if args.skip_network else check_network(log)
    for name, status in net.items():
        log.info("  [net] %-16s %s", name, status)

    from pancancer_niche.io_utils import save_json
    out = save_json({"python": sys.version, "modules": mods, "network": net,
                     "manifest": manifest}, config.log_dir() / "env_check.json")
    log.info("自检报告: %s", out)
    return 0 if not missing_required else 2


if __name__ == "__main__":
    raise SystemExit(main())
