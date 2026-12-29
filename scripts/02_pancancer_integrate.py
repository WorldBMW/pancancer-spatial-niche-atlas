"""02 跨癌种单细胞整合：读取各癌种 scRNA-seq → 质控 → 归一化 → PCA → harmony/scVI 整合 → 批次混淆指标。

运行::

    python scripts/02_pancancer_integrate.py --dataset GSE115978_skcm_scrna --max-cells-per-cancer 3000
    python scripts/02_pancancer_integrate.py --integration harmony --max-cells-per-cancer 5000
    python scripts/02_pancancer_integrate.py --integration scvi --datasets-limit 3

输出
    data/processed/atlas/pancancer_atlas.h5ad            整合后的 AnnData（含 lineage 注释）
    results/tables/atlas_summary_<tag>.tsv               各癌种细胞数与谱系/状态概览
    results/tables/atlas_batch_metrics_<tag>.tsv         批次混淆指标（同批次近邻比例、iLISI、kBET）
    results/figures/atlas_cells_by_cancer_<tag>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="跨癌种单细胞整合")
    ap.add_argument("--dataset", nargs="*", default=None, help="按 id 指定 scRNA 数据集")
    ap.add_argument("--cancer", nargs="*", default=None, help="按癌种指定")
    ap.add_argument("--max-cells-per-cancer", type=int, default=None)
    ap.add_argument("--integration", default=None, choices=["harmony", "scvi", "pca", "none"])
    ap.add_argument("--n-pcs", type=int, default=None)
    ap.add_argument("--max-genes", type=int, default=3000, help="PCA/注释使用的变异基因数上限")
    ap.add_argument("--tag", default="pancan")
    args = ap.parse_args()

    config, log = bootstrap("02_pancancer")
    from pancancer_niche.analysis import atlas, annotation as ann
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    seed = config.get("project.seed", 0)
    np.random.seed(seed)

    records = config.select(ids=args.dataset, cancers=args.cancer) or config.scrna_records()
    records = [r for r in records if r.get("role") == "scrna"]
    if not records:
        log.error("没有可用的 scRNA 数据集记录")
        return 1

    max_cells = args.max_cells_per_cancer or config.get("singlecell.subsample.max_cells_per_cancer", 20000)
    adatas, labels = [], []
    for rec in records:
        try:
            adata = atlas.read_sc_dataset(config.raw_dir() / rec["id"], max_cells=max_cells)
        except Exception as exc:  # noqa: BLE001 - 单个数据集读取失败不阻断
            log.error("%s 读取失败: %s", rec["id"], exc)
            continue
        if adata is None:
            log.warning("%s 未找到表达矩阵（请先运行 01_fetch_data.py --dataset %s）", rec["id"], rec["id"])
            continue
        if adata.n_obs > max_cells:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(adata.n_obs, max_cells, replace=False))
            adata = adata[idx].copy()
            log.info("%s 下采样到 %d 细胞", rec["id"], adata.n_obs)
        adata.obs["sample"] = "%s_s" % rec["id"]
        adatas.append(adata)
        labels.append(rec["cancer"])
        log.info("%s (%s): %d 细胞 × %d 基因", rec["id"], rec["cancer"], adata.n_obs, adata.n_vars)

    if not adatas:
        log.error("没有成功读取任何单细胞数据集")
        return 1

    gene_space = atlas.gene_space_intersection(adatas)
    min_overlap = config.get("atlas.min_genes_overlap", 500)
    if len(gene_space) < min_overlap:
        log.warning("共同基因只有 %d 个（低于阈值 %d），改为各数据集独立保留全基因", len(gene_space), min_overlap)
        gene_space = None
    else:
        log.info("跨癌种共同基因 %d 个", len(gene_space))

    merged = atlas.combine_adatas(adatas, labels, gene_space=gene_space)
    log.info("合并后: %d 细胞 × %d 基因，癌种数 %d", merged.n_obs, merged.n_vars, merged.obs["cancer"].nunique())

    qc = config.get("singlecell.qc", {})
    merged, qc_before, qc_after = atlas.qc_filter(
        merged, min_genes=qc.get("min_genes", 200), max_genes=qc.get("max_genes", 6000),
        min_counts=qc.get("min_counts", 500), max_pct_mt=qc.get("max_pct_mt", 20),
        min_cells=qc.get("min_cells", 3))
    if merged.n_obs < 50:
        log.error("质控后细胞数过少（%d），请放宽 singlecell.qc 阈值", merged.n_obs)
        return 1
    log.info("质控后: %d 细胞 × %d 基因", merged.n_obs, merged.n_vars)

    merged = atlas.normalize_log(merged, target_sum=config.get("singlecell.normalization.target_sum", 1e4))
    merged = atlas.compute_pca(merged, n_pcs=args.n_pcs or config.get("singlecell.integration.n_pcs", 30),
                               max_genes=args.max_genes, seed=seed)
    method = args.integration or config.get("singlecell.integration.method", "harmony")
    if merged.obs["cancer"].nunique() < 2:
        method = "pca"
        log.warning("只有 1 个癌种，跳过跨癌种批次整合")
    used = atlas.integrate(merged, batch_key=config.get("singlecell.integration.batch_key", "cancer"),
                           method=method, n_pcs=config.get("singlecell.integration.n_pcs", 30),
                           seed=seed, logger=log)
    log.info("整合方法: %s（%s）", used["method"], used["note"])

    batch = atlas.batch_confounding_metrics(
        merged.obsm["X_emb"], merged.obs["cancer"].values,
        n_neighbors=config.get("singlecell.batch_check.n_neighbors", 30))
    batch.update(atlas.kbet_acceptance(merged.obsm["X_emb"], merged.obs["cancer"].values))
    log.info("批次混淆: 同批次近邻 %.3f（随机期望 %.3f）/ 归一化 iLISI %.3f / kBET 接受率 %.3f",
             batch["same_batch_nn_fraction"], batch["expected_baseline"],
             batch["ilisi_normalized"], batch["kbet_acceptance_rate"])

    atlas.annotate(merged, min_margin=config.get("annotation.min_lineage_margin", 0.05),
                   min_genes=config.get("annotation.min_marker_genes", 3))
    summary = atlas.atlas_summary(merged)
    log.info("癌种概览:\n%s", summary.to_string(index=False))

    out_h5ad = config.atlas_processed_dir() / ("pancancer_atlas_%s.h5ad" % args.tag)
    merged.write_h5ad(str(out_h5ad))
    log.info("已保存 %s", out_h5ad)

    tables = config.results_dir("tables")
    write_table(summary.to_dict("records"), tables / ("atlas_summary_%s.tsv" % args.tag))
    write_table([{**{"method": used["method"], "note": used["note"]}, **batch}],
                tables / ("atlas_batch_metrics_%s.tsv" % args.tag))
    qc_table = pd.DataFrame({
        "stage": ["before_qc", "after_qc"],
        "n_cells": [qc_before.shape[0], qc_after.shape[0]],
        "median_genes": [float(qc_before["n_genes"].median()), float(qc_after["n_genes"].median())],
        "median_counts": [float(qc_before["total_counts"].median()), float(qc_after["total_counts"].median())],
    })
    write_table(qc_table.to_dict("records"), tables / ("atlas_qc_summary_%s.tsv" % args.tag))

    coverage = (merged.obs.groupby("cancer").size().rename("n").reset_index())
    figures.plot_cancer_coverage(coverage, config.results_dir("figures") / ("atlas_cells_by_cancer_%s" % args.tag))

    record_run(config.log_dir(), "02_pancancer_integrate",
               {"datasets": [r["id"] for r in records], "n_cells": int(merged.n_obs),
                "n_genes": int(merged.n_vars), "cancers": sorted(merged.obs["cancer"].unique().tolist()),
                "integration": used, "batch_metrics": batch, "h5ad": str(out_h5ad)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
