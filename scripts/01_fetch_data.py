"""01 数据获取：按 configs/datasets.yaml 下载真实公开数据（GEO / GDC 多项目 / cBioPortal / 10x）。

运行示例::

    python scripts/01_fetch_data.py --list
    python scripts/01_fetch_data.py --dataset GSE115978_skcm_scrna GSE346380_cosmx_luad
    python scripts/01_fetch_data.py --role scrna --dry-run
    python scripts/01_fetch_data.py --dataset TCGA_PANCAN_expr TCGA_PANCAN_clinical --max-files 50

说明
    所有 URL 来自 GEO FTP / GDC API / cBioPortal API / 10x 官方站点；
    下载完成把文件清单写入 <dataset>/_download_manifest.json，并在
    results/tables/download_status.tsv 汇总状态与体积。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

from pancancer_niche.analysis.annotation import STATE_SIGNATURES  # noqa: E402
from pancancer_niche.analysis.communication import axis_genes  # noqa: E402
from pancancer_niche.data.download import Downloader, fetch_dataset  # noqa: E402
from pancancer_niche.data.registry import coverage_report, plan, status, verify_record  # noqa: E402
from pancancer_niche.io_utils import write_table  # noqa: E402


def signature_genes() -> list:
    """生态位特征相关基因（用于 cBioPortal 按基因拉取表达）。"""
    genes = set()
    for values in STATE_SIGNATURES.values():
        genes.update(values)
    genes.update(axis_genes())
    genes.update(["CD274", "PDCD1LG2", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "CD8A", "CD8B", "B2M"])
    return sorted(genes)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载路线2 所需的真实公开数据集")
    ap.add_argument("--dataset", nargs="*", default=None, help="按 id 指定数据集")
    ap.add_argument("--role", nargs="*", default=None, help="按 role 指定，如 scrna spatial_cosmx icb")
    ap.add_argument("--cancer", nargs="*", default=None, help="按癌种指定，如 BRCA LUAD")
    ap.add_argument("--list", action="store_true", help="只列出清单与本地状态")
    ap.add_argument("--dry-run", action="store_true", help="只显示将要下载的文件")
    ap.add_argument("--force", action="store_true", help="已存在也重新下载")
    ap.add_argument("--max-files", type=int, default=None, help="GDC 单项目文件数上限")
    ap.add_argument("--coverage", action="store_true", help="打印数据覆盖度报告")
    args = ap.parse_args()

    config, log = bootstrap("01_fetch_data")

    if args.coverage:
        report = coverage_report(config.dataset_records())
        log.info("覆盖度: %s", report["per_cancer"])
        log.info("角色分布: %s", report["role_counts"])
        log.info("空间平台: %s", report["spatial_platforms"])
        return 0

    records = config.select(roles=args.role, ids=args.dataset, cancers=args.cancer)
    if not records:
        log.error("没有匹配的数据集记录，请检查 --dataset/--role/--cancer")
        return 1

    for rec in records:
        err = verify_record(rec)
        if err:
            log.warning("清单字段问题 %s: %s", rec.get("id"), err)

    if args.list:
        for row in plan(records, config.raw_dir()):
            log.info("%-28s %-20s %-10s %s", row["dataset"], row["role"], row["status"], row["size"])
        return 0

    dl = Downloader(log, retries=config.get("download.retries", 3),
                    timeout=config.get("download.timeout", 120),
                    chunk=config.get("download.chunk_kb", 1024) * 1024)

    status_rows = []
    for rec in records:
        err = verify_record(rec)
        if err:
            status_rows.append({"dataset": rec.get("id"), "role": rec.get("role"),
                                "cancer": rec.get("cancer"), "status": "config_error", "detail": err})
            continue
        if rec["source"] == "manual":
            log.warning("%s 需人工获取：%s", rec["id"], rec.get("notes", ""))
            status_rows.append({"dataset": rec["id"], "role": rec.get("role"),
                                "cancer": rec.get("cancer"), "status": "manual",
                                "detail": rec.get("notes", "")})
            continue
        rec = dict(rec)
        if rec["source"] == "cbioportal_api" and not rec.get("genes"):
            rec["genes"] = signature_genes()
            log.info("%s 使用生态位特征基因 %d 个向 cBioPortal 申请表达", rec["id"], len(rec["genes"]))
        if args.max_files and rec["source"] == "gdc":
            rec["max_files_per_project"] = args.max_files
        log.info("开始处理 %s (%s / %s)", rec["id"], rec["source"], rec.get("accession"))
        try:
            result = fetch_dataset(dl, rec, config.raw_dir(), force=args.force, dry_run=args.dry_run)
            status_rows.append({"dataset": rec["id"], "role": rec.get("role"),
                                "cancer": rec.get("cancer"),
                                "status": "dry_run" if args.dry_run else "ok",
                                "detail": "%d files" % result["n_files"]})
        except Exception as exc:  # noqa: BLE001 - 单个数据集失败不阻断其余
            log.error("%s 下载失败: %s", rec["id"], exc)
            status_rows.append({"dataset": rec["id"], "role": rec.get("role"),
                                "cancer": rec.get("cancer"), "status": "failed",
                                "detail": str(exc)[:200]})

    # 状态表是全局权威状态，必须覆盖清单内全部数据集，不能只写本次匹配的子集——
    # 否则每次运行都会覆盖掉其余数据集的状态。本次跑过的用最新结果，其余按磁盘推导。
    fresh = {r["dataset"]: r for r in status_rows}
    raw_dir = config.raw_dir()
    full_rows = []
    for rec in config.dataset_records():
        row = status(rec, raw_dir)               # 磁盘真实状态：present/missing + n_files + size + dir
        run = fresh.get(rec["id"])
        if run is not None:
            row["status"] = run["status"]        # 本次跑过：覆盖为 ok/failed/config_error/manual/dry_run
            row["detail"] = run.get("detail", "")
        full_rows.append(row)
    out = write_table(full_rows, config.results_dir("tables") / "download_status.tsv")
    log.info("状态汇总: %s（共 %d 个数据集）", out, len(full_rows))

    for row in plan(records, config.raw_dir()):
        log.info("  %-28s %-8s %-4s %s", row["dataset"], row["status"], row["n_files"], row["size"])
    failed = [r for r in status_rows if r["status"] in ("failed", "config_error")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
