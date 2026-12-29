"""08 预后与免疫治疗响应：泛癌生态位评分（单因素 Cox → K 折 LASSO-Cox → 评分 JSON）、
多癌种 C-index/时间依赖 AUC、ICB 队列响应 AUC 与增量比较。

运行::

    python scripts/08_survival_response.py --training TCGA_PANCAN_expr --max-files 60
    python scripts/08_survival_response.py --skip-training --model data/processed/atlas/niche_score_model.json
    python scripts/08_survival_response.py --icb GSE135222_icb GSE91061_icb GSE78220_icb GSE126044_icb

输入
    results/tables/niche_conservation_all_<tag>.tsv（05 输出，用于选候选特征基因；可缺省）
    configs/datasets.yaml 中的 bulk_training / bulk_validation / icb 记录（需先跑 01）
输出
    data/processed/atlas/niche_score_model.json            评分公式（基因 + 系数 + 元信息）
    results/tables/signature_cox_univariate_<training>.tsv
    results/tables/signature_genes_<training>.tsv
    results/tables/survival_performance_by_cancer.tsv      各癌种 C-index / tdAUC
    results/tables/survival_logrank_by_cancer.tsv
    results/tables/icb_response_summary.tsv
    results/tables/icb_incremental_<cohort>.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def candidate_genes(config, tag: str, log) -> tuple:
    """候选特征基因：保守生态位组成状态的标志基因 + 配受体轴基因。"""
    from pancancer_niche.analysis.annotation import STATE_SIGNATURES
    from pancancer_niche.analysis.communication import axis_genes

    genes, rationale = [], {}
    tables = config.results_dir("tables")
    cons_path = tables / ("niche_conservation_all_%s.tsv" % tag) if tag else None
    if cons_path is not None and cons_path.exists():
        table = pd.read_csv(cons_path, sep="\t")
        kept = table[table.get("class", "intermediate") == "conserved"]
        if kept.empty:
            kept = table.sort_values("conservation_score", ascending=False).head(2)
        for _, row in kept.head(3).iterrows():
            for state in str(row.get("top_states", "")).split(";"):
                state = state.split(":")[0].strip()
                if not state:
                    continue
                for gene in STATE_SIGNATURES.get(state, []):
                    if gene not in genes:
                        genes.append(gene)
                        rationale[gene] = "state:%s" % state
        log.info("从保守生态位组成状态取候选基因 %d 个", len(genes))
    else:
        for state, values in STATE_SIGNATURES.items():
            for gene in values:
                if gene not in genes:
                    genes.append(gene)
                    rationale[gene] = "state:%s" % state
        log.warning("缺少生态位保守性结果，回退为全部状态标志基因（%d 个）", len(genes))

    for gene in axis_genes():
        if gene not in genes:
            genes.append(gene)
            rationale[gene] = "LR_axis"
    return genes, rationale


def train_signature(config, log, training: str, tag: str, p_cutoff: float, model_path: Path) -> dict:
    from pancancer_niche.data import cohorts
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.modeling import signature as sig
    from pancancer_niche.modeling import survival as surv

    try:
        cohort = cohorts.load_cohort(config, training)
    except FileNotFoundError as exc:
        log.error("训练队列不可用: %s", exc)
        return {}
    expr, survival_df = cohort["expr"], cohort["survival"]
    log.info("训练队列 %s: %d 基因 × %d 样本", training, expr.shape[0], expr.shape[1])
    if "os_time" not in survival_df.columns or survival_df["os_time"].isna().all():
        log.error("训练队列缺少 OS 时间字段")
        return {}

    data = survival_df.dropna(subset=["os_time", "os_event"])
    data = data[data["os_time"] > 0]
    shared = [s for s in data.index if s in set(expr.columns)]
    if len(shared) < len(data):
        log.info("临床样本 %d 例，与表达矩阵共有 %d 例（取交集分析）", len(data), len(shared))
    data = data.loc[shared]
    min_samples = config.get("signature.min_samples", 60)
    if len(data) < min_samples:
        log.error("可分析生存样本仅 %d（< %d），请增加 --max-files 或检查临床表", len(data), min_samples)
        return {}
    if int(data["os_event"].sum()) == 0:
        log.error("生存事件数为 0，临床字段（OS_STATUS 等）可能未正确解析，请检查表型列名")
        return {}

    genes, rationale = candidate_genes(config, tag, log)
    keep = sig.filter_features(expr[list(data.index)], genes,
                               min_expr=config.get("signature.min_expression", 0.1),
                               max_missing=config.get("signature.max_missing_fraction", 0.2),
                               min_std=config.get("signature.min_std", 0.05))
    keep = keep[: config.get("signature.max_features", 60)]
    log.info("表达可得特征 %d 个", len(keep))
    if len(keep) < 5:
        log.error("可用特征过少，无法建模（检查基因命名 symbol/ensembl）")
        return {}

    z = sig.zscore_within(expr.loc[keep, data.index], keep).fillna(0.0)
    cox_input = z.T.copy()
    cox_input["_time"] = data["os_time"].values
    cox_input["_event"] = data["os_event"].values

    uni = surv.univariate_cox(cox_input, "_time", "_event", keep)
    write_table(uni.to_dict("records"),
                config.results_dir("tables") / ("signature_cox_univariate_%s.tsv" % training))
    selected = uni[(uni["p"] < p_cutoff) & uni["HR"].notna()]["covariate"].tolist()
    if len(selected) < 5:
        selected = uni.sort_values("p")["covariate"].head(20).tolist()
        log.warning("单因素 Cox 显著基因不足，退化为按 p 排序的前 %d 个", len(selected))
    log.info("进入 LASSO-Cox 的特征 %d 个", len(selected))

    pen, coefs = surv.cross_validated_lasso(
        cox_input[selected], data["os_time"].values, data["os_event"].values,
        penalizers=config.get("signature.lasso_penalizers", [0.02, 0.05, 0.1, 0.2, 0.5]),
        n_splits=config.get("signature.cv_folds", 5), seed=config.get("project.seed", 0))
    if not coefs:
        log.error("LASSO 未保留任何变量，请调小 penalizer 或增加样本")
        return {}
    log.info("最优 penalizer=%.3f，保留 %d 个基因", pen, len(coefs))
    for gene, coef in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))[:10]:
        log.info("  %-10s coef=%+.4f (%s)", gene, coef, rationale.get(gene, ""))

    model_path = sig.save_model(model_path, coefs, meta={
        "training": training, "tag": tag, "penalizer": pen, "n_features": len(coefs),
        "n_samples": int(len(data)), "n_events": int(data["os_event"].sum()),
        "rationale": {g: rationale.get(g, "") for g in coefs},
    })
    write_table([{"gene": g, "coef": c, "rationale": rationale.get(g, "")} for g, c in coefs.items()],
                config.results_dir("tables") / ("signature_genes_%s.tsv" % training))
    log.info("评分模型: %s", model_path)
    return {"coefs": coefs, "penalizer": pen, "model": str(model_path),
            "n_samples": int(len(data)), "n_events": int(data["os_event"].sum())}


def validate_cohorts(config, log, cohorts_ids, coefs, horizons, min_samples) -> list:
    from pancancer_niche.data import cohorts as coh
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.modeling import signature as sig
    from pancancer_niche.modeling import survival as surv
    from pancancer_niche.reporting import figures

    rows = []
    for cohort_id in cohorts_ids:
        try:
            cohort = coh.load_cohort(config, cohort_id)
        except FileNotFoundError as exc:
            log.warning("%s 未下载，跳过: %s", cohort_id, exc)
            continue
        expr, survival_df = cohort["expr"], cohort["survival"]
        if "os_time" not in survival_df.columns or survival_df["os_time"].isna().all():
            log.warning("%s 缺少 OS 字段，跳过", cohort_id)
            continue
        try:
            score = sig.fit_score(expr, coefs)
        except ValueError as exc:
            log.warning("%s 无法计算评分: %s", cohort_id, exc)
            continue
        cancer = cohort.get("cohort", pd.Series(cohort_id, index=score.index))
        perf = surv.performance_by_cancer(score, survival_df, cancer,
                                          horizons=horizons, min_samples=min_samples)
        if perf.empty:
            continue
        perf.insert(0, "cohort", cohort_id)
        rows.append(perf)
        lr = surv.logrank_by_cancer(survival_df, sig.split_high_low(score), cancer)
        if not lr.empty:
            lr.insert(0, "cohort", cohort_id)
            write_table(lr.to_dict("records"),
                        config.results_dir("tables") / ("survival_logrank_by_cancer_%s.tsv" % cohort_id))
        log.info("%s 分层性能（前 5 个癌种）:\n%s", cohort_id,
                 perf.dropna(subset=["c_index"]).head(5).to_string(index=False))
        figures.plot_km(surv.stratified_km(
            survival_df.reindex(score.index)["os_time"].values,
            survival_df.reindex(score.index)["os_event"].values,
            sig.split_high_low(score).values),
            config.results_dir("figures") / ("km_%s" % cohort_id),
            stats_text="pan-cancer score")
    return rows


def validate_icb(config, log, icb_ids, coefs) -> list:
    from pancancer_niche.data import bulk
    from pancancer_niche.data import cohorts as coh
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.modeling import response as resp
    from pancancer_niche.modeling import signature as sig

    rows = []
    for cohort_id in icb_ids:
        try:
            cohort = coh.load_cohort(config, cohort_id)
        except FileNotFoundError as exc:
            log.warning("%s 未下载，跳过: %s", cohort_id, exc)
            continue
        expr, labels = cohort["expr"], cohort["response"]
        if labels is None or len(labels) == 0:
            log.warning("%s 未能解析响应标签（可放 *labels*.tsv 到 data/raw/%s/）", cohort_id, cohort_id)
            continue
        try:
            score = sig.fit_score(expr, coefs)
        except ValueError as exc:
            log.warning("%s 评分失败: %s", cohort_id, exc)
            continue
        common = score.index.intersection(labels.index)
        if len(common) < 10:
            log.warning("%s 可评分且有标签的样本仅 %d，跳过", cohort_id, len(common))
            continue
        baselines = bulk.ssgsea_score(expr[common], bulk.BUILTIN_SIGNATURES)
        summary = resp.response_summary(score.loc[common], labels.loc[common],
                                        group_method=config.get("response.group_by", "median"),
                                        baselines=baselines,
                                        n_bootstrap=config.get("response.n_bootstrap", 1000))
        rows.append({"cohort": cohort_id, **summary})
        if not baselines.empty:
            inc = resp.incremental_value(score.loc[common].values, labels.loc[common].values,
                                         {c: baselines.loc[common, c].values for c in baselines.columns},
                                         n_perm=500, seed=config.get("project.seed", 0))
            write_table(inc.to_dict("records"),
                        config.results_dir("tables") / ("icb_incremental_%s.tsv" % cohort_id))
        corr = resp.correlate_with_immune(score.loc[common], baselines)
        if not corr.empty:
            write_table(corr.to_dict("records"),
                        config.results_dir("tables") / ("icb_immune_correlation_%s.tsv" % cohort_id))
        log.info("%s: n=%d, AUC=%.3f (95%%CI %.3f-%.3f), 高分组响应率=%.2f, 低分组=%.2f, Fisher p=%.3g",
                 cohort_id, summary.get("n", 0), summary.get("auc", np.nan),
                 summary.get("auc_ci_low", np.nan), summary.get("auc_ci_high", np.nan),
                 summary.get("response_rate_high", np.nan), summary.get("response_rate_low", np.nan),
                 summary.get("p", np.nan))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="泛癌生态位评分与预后/响应验证")
    ap.add_argument("--training", default="TCGA_PANCAN_expr")
    ap.add_argument("--tag", default=None, help="05 输出的 tag（用于选候选基因）")
    ap.add_argument("--model", default="data/processed/atlas/niche_score_model.json")
    ap.add_argument("--skip-training", action="store_true")
    ap.add_argument("--validation", nargs="*", default=None, help="外部验证队列 id，默认 METABRIC")
    ap.add_argument("--icb", nargs="*", default=None)
    ap.add_argument("--p-cutoff", type=float, default=None)
    ap.add_argument("--horizons", nargs="*", type=float, default=None)
    args = ap.parse_args()

    config, log = bootstrap("08_survival_response")
    from pancancer_niche.io_utils import write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.modeling import signature as sig

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = config.root / model_path
    horizons = args.horizons or config.get("survival.horizons", [12, 36, 60])
    p_cutoff = args.p_cutoff or config.get("signature.cox_p_cutoff", 0.05)
    min_samples = config.get("survival.min_samples_per_cancer", 30)

    train_info, coefs = {}, {}
    if args.skip_training:
        if not model_path.exists():
            log.error("--skip-training 但模型不存在: %s", model_path)
            return 1
        model = sig.load_model(model_path)
        coefs = model["coefs"]
        log.info("载入已有模型: %d 个基因（%s）", len(coefs), model.get("meta", {}).get("training"))
    else:
        train_info = train_signature(config, log, args.training, args.tag, p_cutoff, model_path)
        if not train_info:
            log.error("训练失败：请先下载 TCGA 泛癌表达与临床（01_fetch_data.py --dataset TCGA_PANCAN_expr TCGA_PANCAN_clinical）")
            return 1
        coefs = train_info["coefs"]

    validation_ids = args.validation or ["METABRIC"]
    perf_rows = validate_cohorts(config, log, validation_ids, coefs, horizons, min_samples)
    if perf_rows:
        perf = pd.concat(perf_rows, ignore_index=True)
        write_table(perf.to_dict("records"),
                    config.results_dir("tables") / "survival_performance_by_cancer.tsv")
        log.info("多癌种性能汇总（C-index 均值 %.3f）", float(np.nanmean(perf["c_index"])))
    else:
        log.warning("没有可用的预后验证队列（需先下载 TCGA 泛癌或 METABRIC）")

    icb_ids = args.icb or [r["id"] for r in config.select(roles=["icb"])
                           if (config.raw_dir() / r["id"]).exists()]
    icb_rows = validate_icb(config, log, icb_ids, coefs) if icb_ids else []
    if icb_rows:
        write_table(icb_rows, config.results_dir("tables") / "icb_response_summary.tsv")
    else:
        log.warning("没有可用的 ICB 队列（需先下载 icb 数据集）")

    record_run(config.log_dir(), "08_survival_response",
               {"training": args.training, "model": str(model_path), "train": {
                   k: v for k, v in train_info.items() if k != "coefs"},
                "coefs": coefs, "validation": validation_ids,
                "icb": [r["cohort"] for r in icb_rows]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
