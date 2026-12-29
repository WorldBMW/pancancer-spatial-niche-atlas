"""05 跨癌种保守/特异生态位判定：生态位类型聚类 → 组成一致性 → 置换检验 → 保守度评分 → 分类。

运行::

    python scripts/05_conservation_analysis.py
    python scripts/05_conservation_analysis.py --input results/tables/niche_atlas_10x_visium_breast_blockA.tsv
    python scripts/05_conservation_analysis.py --n-types 5 --n-perm 1000

输入
    results/tables/niche_atlas_*.tsv（04 输出，含 cancer/sample/niche_id/各状态比例）
输出
    results/tables/niche_type_composition_<tag>.tsv      类型×状态 平均组成
    results/tables/niche_type_consistency_<tag>.tsv      癌种质心余弦/Jaccard/癌种分布
    results/tables/niche_type_permutation_<tag>.tsv      置换检验 z / p / FDR
    results/tables/niche_conservation_all_<tag>.tsv      合并后的总表（含保守度评分与分类）
    results/tables/niche_conserved_<tag>.tsv             保守生态位
    results/tables/niche_specific_<tag>.tsv              癌种特异生态位
    results/tables/niche_by_cancer_share_<tag>.tsv       癌种×类型 出现比例
    results/tables/niche_id_to_type_<tag>.tsv            niche_id → 类型映射（06/07 使用）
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
    ap = argparse.ArgumentParser(description="跨癌种生态位保守性分析")
    ap.add_argument("--input", nargs="*", default=None, help="niche_atlas 表路径（默认取全部）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n-types", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--min-cancers", type=int, default=None)
    args = ap.parse_args()

    config, log = bootstrap("05_conservation")
    from pancancer_niche.analysis import crosscancer as cc
    from pancancer_niche.analysis import niche_conservation as nc
    from pancancer_niche.analysis import annotation as ann
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    seed = config.get("project.seed", 0)
    tables_dir = config.results_dir("tables")

    if args.input:
        paths = [Path(p) if Path(p).is_absolute() else config.root / p for p in args.input]
    else:
        paths = sorted(tables_dir.glob("niche_atlas_*.tsv"))
    if not paths:
        log.error("没有找到 niche_atlas_*.tsv，请先运行 04_niche_atlas.py")
        return 1
    frames = []
    for p in paths:
        if not p.exists():
            log.warning("缺少 %s，跳过", p)
            continue
        frames.append(pd.read_csv(p, sep="\t"))
    if not frames:
        log.error("输入表都不可读")
        return 1
    atlas = pd.concat(frames, ignore_index=True)
    tag = args.tag or "_".join(sorted(atlas["dataset"].astype(str).unique()))
    log.info("载入 %d 个候选生态位，覆盖 %d 个癌种 / %d 个样本",
             len(atlas), atlas["cancer"].nunique(), atlas["sample"].nunique())
    if atlas["cancer"].nunique() < 2:
        log.warning("只有 1 个癌种，置换检验与跨癌种一致性无法给出（结果仅供流程校验）")

    state_cols = [c for c in ann.canonical_states() if c in atlas.columns]
    if not state_cols:
        log.error("niche_atlas 表缺少统一状态列，请检查 04 的注释输出")
        return 1

    n_types = args.n_types or config.get("crosscancer.n_niche_types", 6)
    n_perm = args.n_perm or config.get("crosscancer.n_perm", 500)
    min_cancers = args.min_cancers or config.get("crosscancer.min_cancers", 2)

    result = cc.conservation_table(
        atlas, n_types=n_types, n_perm=n_perm,
        min_state_fraction=config.get("crosscancer.min_state_fraction", 0.05),
        top_states=config.get("crosscancer.top_states", 5),
        fdr_cutoff=config.get("crosscancer.fdr_cutoff", 0.1),
        min_cancers=min_cancers,
        min_cosine_conserved=config.get("crosscancer.min_cosine_conserved", 0.6),
        seed=seed, state_cols=state_cols)
    matrix, types = result["state_matrix"], result["types"]

    # 样本级出现比例（复现证据），供保守度评分使用
    mapping = pd.DataFrame({
        "cancer": cc.cancer_labels_from_index(matrix),
        "sample": cc.sample_labels_from_index(matrix),
        "niche_id": [str(v) for v in (matrix.index.get_level_values("niche_id")
                                      if isinstance(matrix.index, pd.MultiIndex) else matrix.index)],
        "niche_type": np.asarray(types.values),
    })
    membership = pd.crosstab(mapping["sample"], mapping["niche_type"], normalize="index")

    n_total_cancers = int(atlas["cancer"].nunique())
    table = nc.classify(result["table"], n_total_cancers=n_total_cancers,
                        weights=config.get("conservation.weights", {}),
                        sample_membership=membership,
                        conserved_cutoff=config.get("conservation.conserved_score_cutoff", 0.6),
                        specific_cutoff=config.get("conservation.specific_score_cutoff", 0.6),
                        max_specific_coverage=config.get("conservation.max_specific_coverage", 0.25),
                        fdr_cutoff=config.get("crosscancer.fdr_cutoff", 0.1))
    table = cc.integrated_rank(table)
    profile = cc.shared_state_profile(matrix, types)

    tables = config.results_dir("tables")
    profile.to_csv(tables / ("niche_type_composition_%s.tsv" % tag), sep="\t")
    result["consistency"].to_csv(tables / ("niche_type_consistency_%s.tsv" % tag), sep="\t", index=False)
    result["permutation"].to_csv(tables / ("niche_type_permutation_%s.tsv" % tag), sep="\t", index=False)
    table.to_csv(tables / ("niche_conservation_all_%s.tsv" % tag), sep="\t", index=False)
    result["by_cancer"].to_csv(tables / ("niche_by_cancer_share_%s.tsv" % tag), sep="\t")
    mapping.drop_duplicates().to_csv(tables / ("niche_id_to_type_%s.tsv" % tag), sep="\t", index=False)

    conserved = nc.conserved_table(table)
    specific = nc.specific_table(table)
    if not conserved.empty:
        conserved.to_csv(tables / ("niche_conserved_%s.tsv" % tag), sep="\t", index=False)
    if not specific.empty:
        specific.to_csv(tables / ("niche_specific_%s.tsv" % tag), sep="\t", index=False)

    log.info("分类计数: %s", nc.summarize_classes(table))
    if not conserved.empty:
        for _, row in conserved.iterrows():
            log.info("  保守生态位 %s（%s）：出现在 %d 个癌种，余弦 %.2f，Jaccard %.2f，z=%.2f，FDR=%.3g",
                     row["niche_type"], row.get("archetype", ""), int(row["n_cancers"]),
                     row["mean_cosine"], row.get("mean_jaccard", np.nan),
                     row.get("z", np.nan), row.get("fdr", np.nan))
    else:
        log.warning("未检出达到阈值的保守生态位；可用 --n-types / 阈值参数复核（当前最低余弦 %.2f）",
                    config.get("crosscancer.min_cosine_conserved", 0.6))
    if not specific.empty:
        for _, row in specific.iterrows():
            log.info("  癌种特异生态位 %s：主导癌种 %s（占比 %.2f）", row["niche_type"],
                     row.get("dominant_cancer", ""), row.get("dominant_cancer_fraction", np.nan))

    figures.plot_conservation_heatmap(result["by_cancer"],
                                      config.results_dir("figures") / ("niche_by_cancer_share_%s" % tag))
    figures.plot_conservation_scores(table, config.results_dir("figures") / ("niche_conservation_%s" % tag))
    figures.plot_composition_heatmap(profile, config.results_dir("figures") / ("niche_type_composition_%s" % tag),
                                      title="niche type state composition (%s)" % tag)

    record_run(config.log_dir(), "05_conservation_analysis",
               {"tag": tag, "n_niches": int(len(atlas)), "n_types": int(len(table)),
                "n_cancers": n_total_cancers, "n_perm": int(n_perm),
                "classes": nc.summarize_classes(table),
                "conserved": conserved["niche_type"].tolist() if not conserved.empty else [],
                "specific": specific["niche_type"].tolist() if not specific.empty else [],
                "focal_niche": nc.select_focal_niche(table)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
