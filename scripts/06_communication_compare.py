"""06 跨癌种配受体轴比较：保守生态位内 vs 外、癌种间 log2 ratio 差异与置换 p。

运行::

    python scripts/06_communication_compare.py --tag 10x_visium_breast_blockA_GSE346380_cosmx_luad
    python scripts/06_communication_compare.py --focal-niche NT1 --min-cells 50

输入
    results/tables/niche_spot_table_<tag>.tsv（04 输出）
    results/tables/niche_id_to_type_<tag>.tsv（05 输出）
    data/processed/spatial/<dataset>_<sample>_expr.npz（04 输出）
输出
    results/tables/niche_communication_long_<tag>.tsv     逐样本逐轴信号对比
    results/tables/niche_communication_axes_<tag>.tsv     跨癌种轴汇总与分类
    results/tables/niche_communication_de_<tag>.tsv       焦点生态位内外差异基因
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def resolve_tag(config, tables_dir: Path, tag: str) -> str:
    if tag:
        return tag
    candidates = sorted(tables_dir.glob("niche_spot_table_*.tsv"))
    if not candidates:
        return ""
    return candidates[0].name.replace("niche_spot_table_", "").replace(".tsv", "")


def main() -> int:
    ap = argparse.ArgumentParser(description="跨癌种配受体通讯比较")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--focal-niche", default=None, help="焦点生态位类型（默认取 05 的保守度最高者）")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--min-cells", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()

    config, log = bootstrap("06_communication_compare")
    from pancancer_niche.analysis import communication as cmod
    from pancancer_niche.analysis import niche_conservation as nc
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    tables_dir = config.results_dir("tables")
    tag = resolve_tag(config, tables_dir, args.tag)
    if not tag:
        log.error("未找到 niche_spot_table_*.tsv，请先运行 04_niche_atlas.py")
        return 1

    spot_path = tables_dir / ("niche_spot_table_%s.tsv" % tag)
    map_path = tables_dir / ("niche_id_to_type_%s.tsv" % tag)
    if not spot_path.exists():
        log.error("缺少 %s，请先运行 04_niche_atlas.py", spot_path)
        return 1
    spots = pd.read_csv(spot_path, sep="\t")
    if map_path.exists():
        mapping = pd.read_csv(map_path, sep="\t")
        spots = spots.merge(mapping[["sample", "niche_id", "niche_type"]],
                            on=["sample", "niche_id"], how="left")
    else:
        log.warning("缺少 %s，退化为按 niche_id 比较（跨样本不可比）", map_path.name)
        spots["niche_type"] = spots["niche_id"]

    focal = args.focal_niche
    if focal is None:
        cons_path = tables_dir / ("niche_conservation_all_%s.tsv" % tag)
        if cons_path.exists():
            focal = nc.select_focal_niche(pd.read_csv(cons_path, sep="\t"))
        if focal is None:
            focal = str(spots["niche_type"].dropna().iloc[0])
    log.info("焦点生态位类型: %s", focal)

    min_cells = args.min_cells or config.get("communication.min_cells_per_state", 20)
    n_perm = args.n_perm or config.get("communication.n_perm", 200)
    exprs: dict = {}
    for npz in sorted(config.spatial_processed_dir().glob("*_expr.npz")):
        key = npz.name.replace("_expr.npz", "")
        exprs[key] = npz

    long_tables, de_tables = [], []
    all_samples = list(pd.unique(spots["sample"]))
    samples = all_samples[: args.max_samples] if args.max_samples else all_samples
    for sample in samples:
        sub = spots[spots["sample"] == sample].reset_index(drop=True)
        key = next((k for k in exprs if k == sample or sample.endswith(k) or k in sample), None)
        if key is None:
            log.warning("样本 %s 找不到表达矩阵 npz，跳过", sample)
            continue
        data = np.load(exprs[key], allow_pickle=True)
        matrix = data["matrix"]
        genes = [str(g) for g in data["genes"]]
        if matrix.shape[1] != len(sub):
            log.warning("样本 %s 表达矩阵列数(%d) 与斑点表(%d) 不一致，跳过", sample, matrix.shape[1], len(sub))
            continue
        expr = pd.DataFrame(matrix, index=genes)
        table = cmod.interaction_scores(expr, sub["dominant_state"].astype(str).values,
                                        sub["niche_type"].astype(str).values, focal_niche=focal,
                                        n_perm=n_perm, min_cells=min_cells,
                                        seed=config.get("project.seed", 0))
        if not table.empty:
            table.insert(0, "sample", sample)
            table.insert(0, "cancer", sub["cancer"].iloc[0])
            long_tables.append(table)
            log.info("%s: %d 条轴（其中 %d 条 FDR<%.2f）", sample, len(table),
                     int((table["fdr"] < config.get("communication.fdr_cutoff", 0.1)).sum()),
                     config.get("communication.fdr_cutoff", 0.1))
        else:
            inside_n = int((sub["niche_type"].astype(str) == focal).sum())
            log.info("%s 不含焦点生态位 %s（%d 个观测）或各状态细胞数不足 %d，跳过",
                     sample, focal, inside_n, min_cells)
        de = cmod.niche_vs_nonniche_de(expr, sub["niche_type"].astype(str).values, focal_niche=focal,
                                       min_cells=min_cells)
        if not de.empty:
            de.insert(0, "cancer", sub["cancer"].iloc[0])
            de.insert(0, "sample", sample)
            de_tables.append(de.head(300))

    if not long_tables:
        log.error("未能计算任何配受体信号（检查状态标签与表达矩阵匹配）")
        return 1

    comm = pd.concat(long_tables, ignore_index=True)
    comm.to_csv(tables_dir / ("niche_communication_long_%s.tsv" % tag), sep="\t", index=False)
    axes = cmod.compare_across_cancers(comm, n_perm=config.get("crosscancer.n_perm", 500),
                                       seed=config.get("project.seed", 0))
    if axes.empty:
        axes = cmod.aggregate_by_axis(comm).rename(columns={"mean_log2_ratio": "mean_log2_ratio"})
    axes = cmod.classify_axes(axes, fdr_cutoff=config.get("communication.fdr_cutoff", 0.1),
                              min_abs_log2=config.get("communication.min_abs_log2_ratio", 0.5),
                              min_cancer_consistency=0.7)
    axes.to_csv(tables_dir / ("niche_communication_axes_%s.tsv" % tag), sep="\t", index=False)
    show_cols = [c for c in ("axis", "mean_log2_ratio", "positive_fraction", "p", "axis_class")
                 if c in axes.columns]
    log.info("跨癌种配受体轴 Top:\n%s", axes.head(10)[show_cols].to_string(index=False))

    if de_tables:
        de_all = pd.concat(de_tables, ignore_index=True)
        agg = (de_all.groupby("gene")
               .agg(mean_log2fc=("log2fc", "mean"), min_fdr=("fdr", "min"),
                    n_samples=("sample", "nunique")).reset_index()
               .sort_values("mean_log2fc", ascending=False))
        agg.head(500).to_csv(tables_dir / ("niche_communication_de_%s.tsv" % tag), sep="\t", index=False)
        log.info("焦点生态位内上调基因 Top10: %s", ", ".join(agg["gene"].head(10).astype(str)))

    figures.plot_lr_axis_comparison(axes, config.results_dir("figures") / ("niche_communication_axes_%s" % tag))
    record_run(config.log_dir(), "06_communication_compare",
               {"tag": tag, "focal_niche": focal, "n_samples": len(samples),
                "n_axes": int(len(axes)), "n_perm": int(n_perm),
                "conserved_axes": axes[axes["axis_class"] == "conserved_axis"]["axis"].tolist()
                if "axis_class" in axes else []})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
