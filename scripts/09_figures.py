"""09 图表汇总：把 02/04/05/06/07/08 落盘的真实结果表整理成一致的论文级图板。

原则：每张图只来源于已落盘的真实结果表；源表缺失时该图明确跳过并记录原因，
      绝不使用默认值/随机数/模板曲线补齐（保证图与文件一一对应、可审计）。

运行::
    python scripts/09_figures.py                       # 自动取最新 tag
    python scripts/09_figures.py --tag <tag>           # 指定 04/05 输出的 tag
    python scripts/09_figures.py --training TCGA_PANCAN_expr   # Cox 森林图的训练队列

输入（均为前序脚本产物，缺一即跳过对应图）
    results/tables/niche_spot_table_<tag>.tsv          → 空间生态位图
    results/tables/niche_atlas_<tag>.tsv               → 组成热图 / 癌种覆盖
    results/tables/niche_by_cancer_share_<tag>.tsv     → 跨癌种保守度热图
    results/tables/niche_conservation_all_<tag>.tsv    → 保守度评分条形图
    results/tables/niche_communication_axes_<tag>.tsv  → 配受体轴比较条形图
    results/tables/signature_cox_univariate_<training>.tsv → Cox 森林图

输出
    results/figures/fig_*.png + .pdf
    results/tables/figure_inventory_<tag>.tsv          # 图 → 源表 → 形状 → 产物 的审计清单
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import pandas as pd  # noqa: E402


def resolve_tag(tables_dir: Path, given: str | None, log) -> str:
    if given:
        return given
    cands = sorted(tables_dir.glob("niche_atlas_*.tsv"),
                   key=lambda p: p.stat().st_size, reverse=True)
    if not cands:
        raise FileNotFoundError("未找到 results/tables/niche_atlas_*.tsv，请先跑 04")
    tag = cands[0].name[len("niche_atlas_"):-len(".tsv")]
    log.info("自动选定 tag = %s（取最大的 niche_atlas 表）", tag)
    return tag


def _read(path: Path, log) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, sep="\t")
    except Exception as exc:  # noqa: BLE001
        log.warning("读取失败 %s: %s", path.name, exc)
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="图表汇总（图与真实结果表一一对应）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--training", default="TCGA_PANCAN_expr")
    args = ap.parse_args()

    config, log = bootstrap("09_figures")
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    tables = config.results_dir("tables")
    figs = config.results_dir("figures")
    tag = resolve_tag(tables, args.tag, log)
    log.info("tag = %s", tag)

    meta_cols = {"niche_id", "n_obs", "cancer", "sample", "platform",
                 "dataset", "top_states", "archetype", "niche_type"}
    inv = []  # (figure, source, shape, png, pdf, generated, reason)

    def _record(fig_name, src: Path | None, df: pd.DataFrame | None, out_base: Path,
                generated: bool, reason: str = ""):
        inv.append({
            "figure": fig_name,
            "source_file": src.name if src else "",
            "source_shape": "%dx%d" % df.shape if df is not None else "",
            "output_png": str(out_base.with_suffix(".png")),
            "output_pdf": str(out_base.with_suffix(".pdf")),
            "generated": generated,
            "skip_reason": reason,
        })

    # 1) 空间生态位图（spot_table 存的是 niche_id，需 join 05 的 niche_id → niche_type 映射）
    src = tables / ("niche_spot_table_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_niche_map"
    mapped_df, map_note = df, ""
    if df is not None and {"x", "y", "sample"}.issubset(df.columns):
        if "niche_type" not in df.columns and "niche_id" in df.columns:
            map_path = tables / ("niche_id_to_type_%s.tsv" % tag)
            m = _read(map_path, log)
            if m is not None and {"niche_id", "niche_type"}.issubset(m.columns):
                mapped_df = df.merge(m[["niche_id", "niche_type"]], on="niche_id", how="left")
                map_note = " (+niche_type via %s, %d unmatched)" % (
                    map_path.name, int(mapped_df["niche_type"].isna().sum()))
            elif "domain" in df.columns:
                mapped_df = df.rename(columns={"domain": "niche_type"})
                map_note = " (using 'domain' as niche_type)"
    if mapped_df is not None and {"x", "y", "niche_type", "sample"}.issubset(mapped_df.columns) \
            and mapped_df["niche_type"].notna().any():
        figures.plot_niche_map(mapped_df, out)
        log.info("fig_niche_map: %d 行  ← %s%s", len(mapped_df), src.name, map_note)
        _record("fig_niche_map", src, mapped_df, out, True)
    else:
        log.warning("跳过 fig_niche_map（缺 %s 或列不全）", src.name)
        _record("fig_niche_map", src, df, out, False, "missing source or columns")

    # 2) 生态位原型 × 细胞状态 组成热图
    src = tables / ("niche_atlas_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_archetype_composition"
    if df is not None and "archetype" in df.columns:
        state_cols = [c for c in df.columns if c not in meta_cols]
        comp = df.groupby("archetype")[state_cols].mean()
        figures.plot_composition_heatmap(comp, out, title="niche archetype x cell state")
        log.info("fig_archetype_composition: %s  ← %s", comp.shape, src.name)
        _record("fig_archetype_composition", src, comp, out, True)
    else:
        log.warning("跳过 fig_archetype_composition（缺 %s）", src.name)
        _record("fig_archetype_composition", src, df, out, False, "missing source")

    # 3) 跨癌种生态位类型份额热图（保守性直观检查）
    src = tables / ("niche_by_cancer_share_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_conservation_heatmap"
    if df is not None and "cancer" in df.columns:
        by_cancer = df.set_index("cancer")
        figures.plot_conservation_heatmap(by_cancer, out)
        log.info("fig_conservation_heatmap: %s  ← %s", by_cancer.shape, src.name)
        _record("fig_conservation_heatmap", src, by_cancer, out, True)
    else:
        log.warning("跳过 fig_conservation_heatmap（缺 %s）", src.name)
        _record("fig_conservation_heatmap", src, df, out, False, "missing source")

    # 4) 各生态位类型保守度评分条形图（按分类着色）
    src = tables / ("niche_conservation_all_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_conservation_scores"
    if df is not None and "conservation_score" in df.columns:
        figures.plot_conservation_scores(df, out, score_col="conservation_score",
                                         label_col="niche_type")
        log.info("fig_conservation_scores: %d 行  ← %s", len(df), src.name)
        _record("fig_conservation_scores", src, df, out, True)
    else:
        log.warning("跳过 fig_conservation_scores（缺 %s）", src.name)
        _record("fig_conservation_scores", src, df, out, False, "missing source")

    # 5) 配受体轴跨癌种富集比较
    src = tables / ("niche_communication_axes_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_lr_axes"
    if df is not None and "mean_log2_ratio" in df.columns and "axis" in df.columns:
        figures.plot_lr_axis_comparison(df, out, value_col="mean_log2_ratio",
                                        label_col="axis", top_n=20)
        log.info("fig_lr_axes: %d 行  ← %s", len(df), src.name)
        _record("fig_lr_axes", src, df, out, True)
    else:
        log.warning("跳过 fig_lr_axes（缺 %s）", src.name)
        _record("fig_lr_axes", src, df, out, False, "missing source")

    # 6) 各癌种候选生态位数（透明报告样本量）
    src = tables / ("niche_atlas_%s.tsv" % tag)
    df = _read(src, log)
    out = figs / "fig_cancer_coverage"
    if df is not None and "cancer" in df.columns:
        cov = df.groupby("cancer").size().reset_index(name="n")
        figures.plot_cancer_coverage(cov, out, title="candidate niches per cancer")
        log.info("fig_cancer_coverage: %d 癌种  ← %s", len(cov), src.name)
        _record("fig_cancer_coverage", src, cov, out, True)
    else:
        log.warning("跳过 fig_cancer_coverage（缺 %s）", src.name)
        _record("fig_cancer_coverage", src, df, out, False, "missing source")

    # 7) Cox 森林图（单因素 HR，来自 08 落盘的真实表）
    src = tables / ("signature_cox_univariate_%s.tsv" % args.training)
    df = _read(src, log)
    out = figs / "fig_cox_forest"
    if df is not None and {"covariate", "HR", "lower", "upper"}.issubset(df.columns):
        sub = df[df["p"] < 0.05] if "p" in df.columns and (df["p"] < 0.05).sum() >= 5 \
            else df.sort_values("p").head(25)
        figures.plot_forest(sub, out)
        log.info("fig_cox_forest: %d 基因（%s 队列）← %s", len(sub), args.training, src.name)
        _record("fig_cox_forest", src, sub, out, True)
    else:
        log.warning("跳过 fig_cox_forest（缺 %s 或列不全）", src.name)
        _record("fig_cox_forest", src, df, out, False, "missing source or columns")

    # 8) ICB 响应预测 AUC 森林图（来自 08 落盘的 icb_response_summary.tsv）
    src = tables / "icb_response_summary.tsv"
    df = _read(src, log)
    out = figs / "fig_icb_auc_forest"
    if df is not None and {"cohort", "auc", "auc_ci_low", "auc_ci_high"}.issubset(df.columns):
        figures.plot_icb_auc_forest(df, out)
        log.info("fig_icb_auc_forest: %d 队列  ← %s", len(df), src.name)
        _record("fig_icb_auc_forest", src, df, out, True)
    else:
        log.warning("跳过 fig_icb_auc_forest（缺 %s 或列不全）", src.name)
        _record("fig_icb_auc_forest", src, df, out, False, "missing source or columns")

    # 9) ICB 高/低生态位评分分组响应率对比条形图
    out = figs / "fig_icb_response_rate"
    if df is not None and {"cohort", "response_rate_high", "response_rate_low"}.issubset(df.columns):
        figures.plot_icb_response_rate(df, out)
        log.info("fig_icb_response_rate: %d 队列  ← %s", len(df), src.name)
        _record("fig_icb_response_rate", src, df, out, True)
    else:
        log.warning("跳过 fig_icb_response_rate（缺列）")
        _record("fig_icb_response_rate", src, df, out, False, "missing columns")

    # 写审计清单
    inv_path = tables / ("figure_inventory_%s.tsv" % tag)
    write_table(inv, inv_path)
    n_gen = sum(1 for r in inv if r["generated"])
    n_skip = len(inv) - n_gen
    log.info("图表清单已写 %s：生成 %d 张，跳过 %d 张", inv_path.name, n_gen, n_skip)
    if n_skip:
        for r in inv:
            if not r["generated"]:
                log.info("  跳过 %s：%s（源：%s）", r["figure"], r["skip_reason"], r["source_file"])

    record_run(config.log_dir(), "09_figures",
               {"tag": tag, "training": args.training,
                "n_generated": n_gen, "n_skipped": n_skip,
                "inventory": str(inv_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
