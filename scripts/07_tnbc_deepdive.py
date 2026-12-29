"""07 TNBC 重点拆解：生态位组成与跨癌种横向比较、TNBC 富集/特异生态位。

运行::

    python scripts/07_tnbc_deepdive.py
    python scripts/07_tnbc_deepdive.py --tag 10x_visium_breast_blockA --focus-cancer BRCA

输入
    results/tables/niche_conservation_all_<tag>.tsv、niche_by_cancer_share_<tag>.tsv、
    niche_id_to_type_<tag>.tsv、niche_atlas_<tag>.tsv（04/05 输出）
输出
    results/tables/tnbc_niche_composition_<tag>.tsv    TNBC 内各生态位类型的组成与占比
    results/tables/tnbc_vs_others_<tag>.tsv            每个类型的 TNBC 占比 vs 其他癌种（Fisher）
    results/tables/tnbc_specific_types_<tag>.tsv       TNBC 富集/特异的生态位类型
    results/figures/tnbc_niche_share_<tag>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def resolve_tag(tables_dir: Path, tag: str) -> str:
    if tag:
        return tag
    candidates = sorted(tables_dir.glob("niche_conservation_all_*.tsv"))
    if candidates:
        return candidates[0].name.replace("niche_conservation_all_", "").replace(".tsv", "")
    candidates = sorted(tables_dir.glob("niche_atlas_*.tsv"))
    if candidates:
        return candidates[0].name.replace("niche_atlas_", "").replace(".tsv", "")
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="TNBC 重点瘤种深度拆解")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--focus-cancer", default="BRCA")
    ap.add_argument("--focus-label", default="TNBC", help="报告中使用的重点瘤种名称")
    ap.add_argument("--exclude-sample", action="append", default=[],
                    help="从重点癌种中剔除的样本（可重复给出）；用于亚型未确认、不能计入该亚型的样本")
    args = ap.parse_args()

    config, log = bootstrap("07_tnbc_deepdive")
    from scipy import stats

    from pancancer_niche.analysis import annotation as ann
    from pancancer_niche.analysis import crosscancer as cc
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    tables_dir = config.results_dir("tables")
    tag = resolve_tag(tables_dir, args.tag)
    if not tag:
        log.error("未找到 04/05 的输出，请先运行 04_niche_atlas.py 与 05_conservation_analysis.py")
        return 1

    atlas_path = tables_dir / ("niche_atlas_%s.tsv" % tag)
    share_path = tables_dir / ("niche_by_cancer_share_%s.tsv" % tag)
    if not atlas_path.exists():
        log.error("缺少 %s", atlas_path)
        return 1
    atlas = pd.read_csv(atlas_path, sep="\t")
    focus = args.focus_cancer
    if focus not in set(atlas["cancer"]):
        log.warning("数据中没有 %s，改用 %s 作为重点癌种", focus, atlas["cancer"].iloc[0])
        focus = atlas["cancer"].iloc[0]

    type_map_path = tables_dir / ("niche_id_to_type_%s.tsv" % tag)
    if type_map_path.exists():
        mapping = pd.read_csv(type_map_path, sep="\t")[["sample", "niche_id", "niche_type"]]
        atlas = atlas.merge(mapping, on=["sample", "niche_id"], how="left")
    else:
        log.warning("缺少 niche_id → niche_type 映射，退化为按 niche_id 分析")
        atlas["niche_type"] = atlas["niche_id"]

    state_cols = [c for c in ann.canonical_states() if c in atlas.columns]
    focus_niches = atlas[atlas["cancer"] == focus]
    excluded = [s for s in args.exclude_sample]
    if excluded:
        n_before = int(focus_niches["sample"].nunique())
        focus_niches = focus_niches[~focus_niches["sample"].isin(set(excluded))]
        log.info("按 --exclude-sample 剔除 %d 个样本，重点癌种样本 %d → %d（剔除：%s）",
                 len(excluded), n_before, focus_niches["sample"].nunique(), ", ".join(excluded))
    other_niches = atlas[atlas["cancer"] != focus]
    log.info("%s 候选生态位 %d 个（%d 个样本）；其他癌种 %d 个（%d 个癌种）",
             args.focus_label, len(focus_niches), focus_niches["sample"].nunique(),
             len(other_niches), other_niches["cancer"].nunique())

    comp = focus_niches.groupby("niche_type")[state_cols].mean()
    comp["n_niches"] = focus_niches.groupby("niche_type").size()
    comp["archetype"] = [ann.match_archetype(row[state_cols])[0] for _, row in comp.iterrows()]
    comp["top_states"] = [ann.describe_niche(row[state_cols]) for _, row in comp.iterrows()]
    comp = comp.sort_values("n_niches", ascending=False)
    comp.to_csv(tables_dir / ("tnbc_niche_composition_%s.tsv" % tag), sep="\t")
    log.info("%s 生态位类型构成:\n%s", args.focus_label,
             comp[["n_niches", "archetype", "top_states"]].to_string())

    # 每个类型：TNBC 内出现比例 vs 其他癌种出现比例（样本层面，Fisher 精确检验）
    def fractions(table):
        if table.empty:
            return pd.Series(dtype=float), 0
        per_sample = pd.crosstab(table["sample"], table["niche_type"])
        total = max(per_sample.shape[0], 1)
        return (per_sample > 0).sum(axis=0) / total, total

    frac_focus, n_focus = fractions(focus_niches)
    frac_other, n_other = fractions(other_niches)
    types = sorted(set(frac_focus.index) | set(frac_other.index))
    rows = []
    for niche_type in types:
        a = int(round(frac_focus.get(niche_type, 0.0) * n_focus))
        b = n_focus - a
        c = int(round(frac_other.get(niche_type, 0.0) * n_other)) if n_other else 0
        d = n_other - c
        if n_other:
            odds, p = stats.fisher_exact([[a, b], [c, d]])
        else:
            odds, p = np.nan, np.nan
        rows.append({
            "niche_type": niche_type,
            "focus_fraction": float(frac_focus.get(niche_type, 0.0)),
            "other_fraction": float(frac_other.get(niche_type, 0.0)),
            "odds_ratio": float(odds) if np.isfinite(odds) else np.nan,
            "p": float(p) if np.isfinite(p) else np.nan,
            "n_focus_samples": int(n_focus), "n_other_samples": int(n_other),
            "enriched_in_focus": bool(np.isfinite(p) and p < 0.05
                                      and frac_focus.get(niche_type, 0.0) > frac_other.get(niche_type, 0.0)),
        })
    compare = pd.DataFrame(rows)
    if not compare.empty:
        pvals = compare["p"].values
        order = np.argsort(np.where(np.isfinite(pvals), pvals, 1.0))
        adjusted = pvals[order] * len(order) / (np.arange(len(order)) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        fdr = np.full(len(pvals), np.nan)
        fdr[order] = np.minimum(adjusted, 1.0)
        compare["fdr"] = fdr
        compare = compare.sort_values(["enriched_in_focus", "focus_fraction"], ascending=False)
    compare.to_csv(tables_dir / ("tnbc_vs_others_%s.tsv" % tag), sep="\t", index=False)

    special = compare[(compare["enriched_in_focus"]) | (compare["focus_fraction"] >= 0.8)] if not compare.empty else compare
    if not special.empty:
        special.to_csv(tables_dir / ("tnbc_specific_types_%s.tsv" % tag), sep="\t", index=False)
        log.info("%s 富集/特异生态位类型: %s", args.focus_label,
                 ", ".join(special["niche_type"].astype(str).head(8)))
    else:
        log.warning("%s 未检出达到阈值的富集生态位（多为样本量限制，需扩充 %s 空间队列）",
                    args.focus_label, args.focus_label)

    if share_path.exists():
        share = pd.read_csv(share_path, sep="\t", index_col=0)
        if focus in share.index and len(share.index) > 1:
            others = share.drop(index=focus).mean(axis=0)
            if excluded:
                # 剔除后按剩余样本在生态位层面重算重点癌种的型份额
                recomputed = pd.crosstab(focus_niches["niche_type"], focus_niches["cancer"],
                                         normalize="columns")
                focus_share = recomputed.iloc[:, 0].reindex(share.columns).fillna(0.0)
            else:
                focus_share = share.loc[focus]
            delta = pd.DataFrame({"focus": focus_share, "others_mean": others})
            delta["delta"] = delta["focus"] - delta["others_mean"]
            delta.sort_values("delta", ascending=False).to_csv(
                tables_dir / ("tnbc_share_delta_%s.tsv" % tag), sep="\t")
            log.info("相对其他癌种平均份额的增益 Top3: %s",
                     ", ".join("%s(%+.2f)" % (k, v) for k, v in
                               delta["delta"].sort_values(ascending=False).head(3).items()))

    figures.plot_conservation_scores(
        compare.rename(columns={"focus_fraction": "conservation_score"}),
        config.results_dir("figures") / ("tnbc_niche_share_%s" % tag),
        score_col="conservation_score", label_col="niche_type")

    record_run(config.log_dir(), "07_tnbc_deepdive",
               {"tag": tag, "focus_cancer": focus, "n_focus_niches": int(len(focus_niches)),
                "n_focus_samples": int(focus_niches["sample"].nunique()),
                "excluded_samples": excluded,
                "n_other_niches": int(len(other_niches)),
                "n_other_samples": int(n_other),
                "enriched_types": special["niche_type"].astype(str).tolist() if not special.empty else []})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
