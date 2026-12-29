"""03 统一细胞注释：谱系 + 状态（跨癌种同一套名字）与样本级组成表。

运行::

    python scripts/03_unified_annotation.py --h5ad data/processed/atlas/pancancer_atlas_pancan.h5ad
    python scripts/03_unified_annotation.py --h5ad ... --prefer-scanpy

输出
    data/processed/atlas/pancancer_atlas_annotated.h5ad
    results/tables/annotation_state_composition_by_cancer_<tag>.tsv
    results/tables/annotation_lineage_composition_by_cancer_<tag>.tsv
    results/tables/annotation_archetypes_<tag>.tsv        生态位原型与状态的对照（供 05 解读）
    results/figures/annotation_states_<tag>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import pandas as pd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="统一细胞注释")
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--tag", default=None, help="输出后缀，默认取 h5ad 名")
    ap.add_argument("--prefer-scanpy", action="store_true", help="scanpy 可用时用 sc.tl.score_genes 打分")
    ap.add_argument("--min-margin", type=float, default=None)
    args = ap.parse_args()

    config, log = bootstrap("03_annotation")
    from pancancer_niche.analysis import atlas, annotation as ann
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    import anndata as ad

    path = Path(args.h5ad)
    if not path.is_absolute():
        path = config.root / path
    if not path.exists():
        log.error("未找到 %s，请先运行 02_pancancer_integrate.py", path)
        return 1
    tag = args.tag or path.stem.replace("pancancer_atlas_", "")

    adata = ad.read_h5ad(str(path))
    log.info("载入 %s: %d 细胞 × %d 基因", path.name, adata.n_obs, adata.n_vars)

    min_margin = args.min_margin if args.min_margin is not None else config.get("annotation.min_lineage_margin", 0.05)
    lineage_scores = atlas.annotate(adata, min_margin=min_margin,
                                    min_genes=config.get("annotation.min_marker_genes", 3))
    # 若需要与 scanpy 打分对照，再算一遍（不写回 obs，只做一致性日志）
    if args.prefer_scanpy:
        alt = atlas.score_signatures(adata, ann.LINEAGE_MARKERS, prefer_scanpy=True)
        if not alt.empty and not lineage_scores.empty:
            common = alt.index.intersection(lineage_scores.index)
            agree = (alt.loc[common].idxmax(axis=1) == lineage_scores.loc[common].idxmax(axis=1)).mean()
            log.info("scanpy 打分与 numpy 打分的谱系注释一致率: %.3f", float(agree))

    log.info("谱系分布:\n%s", adata.obs["lineage"].value_counts().to_string())
    log.info("状态分布:\n%s", adata.obs["state"].value_counts().to_string())

    tables = config.results_dir("tables")
    state_comp = ann.state_composition(adata.obs, "cancer", "state")
    lineage_comp = ann.state_composition(adata.obs, "cancer", "lineage")
    state_comp.to_csv(tables / ("annotation_state_composition_by_cancer_%s.tsv" % tag), sep="\t")
    lineage_comp.to_csv(tables / ("annotation_lineage_composition_by_cancer_%s.tsv" % tag), sep="\t")
    log.info("癌种×状态 组成表:\n%s", state_comp.round(3).to_string())

    arche = pd.DataFrame([
        {"archetype": name, "definition": ";".join("%s=%.1f" % (k, v) for k, v in weights.items())}
        for name, weights in ann.NICHE_ARCHETYPES.items()
    ])
    write_table(arche.to_dict("records"), tables / ("annotation_archetypes_%s.tsv" % tag))

    out = config.atlas_processed_dir() / ("pancancer_atlas_annotated_%s.h5ad" % tag)
    adata.write_h5ad(str(out))
    log.info("已保存 %s", out)

    figures.plot_composition_heatmap(state_comp, config.results_dir("figures") / ("annotation_states_%s" % tag),
                                     title="state composition by cancer (%s)" % tag)
    record_run(config.log_dir(), "03_unified_annotation",
               {"h5ad": str(path), "out": str(out), "n_cells": int(adata.n_obs),
                "states": adata.obs["state"].value_counts().to_dict(),
                "lineages": adata.obs["lineage"].value_counts().to_dict()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
