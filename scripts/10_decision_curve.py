"""10 决策曲线：生态位评分的临床净获益边界。

两件事：
1. METABRIC 5 年总生存的生存型决策曲线（Vickers）：临床模型（分期+分级） vs 加上生态位评分；
2. 四个 ICB 队列响应判别的决策曲线：生态位评分 vs 同数据上最优的免疫状态签名（阳性对照）。

运行::

    python scripts/10_decision_curve.py
    python scripts/10_decision_curve.py --horizon 60 --bootstrap 1000

输出
    results/tables/decision_curve_metabric.tsv        生存型净获益（阈值 0.05-0.60）
    results/tables/decision_curve_metabric_delta.tsv  关键阈值上的 ΔNB 与 bootstrap 区间
    results/tables/decision_curve_icb.tsv             各 ICB 队列响应判别净获益
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def km_survival(times: np.ndarray, events: np.ndarray, horizon: float) -> float:
    """Kaplan-Meier 在 horizon 处的生存率。"""
    order = np.argsort(times)
    times, events = times[order], events[order]
    at_risk = len(times)
    surv = 1.0
    for i, (t, e) in enumerate(zip(times, events)):
        if t > horizon:
            break
        if e == 1:
            surv *= 1.0 - 1.0 / at_risk
        at_risk -= 1
    return float(surv)


def net_benefit_survival(risk: np.ndarray, times: np.ndarray, events: np.ndarray,
                         threshold: float, horizon: float) -> float:
    """生存结局在给定阈值下的净获益（Vickers 生存型 DCA）。

    净获益 = P(判为高危) * [F(t|高危) - S(t|高危) * pt/(1-pt)]
    阈值取到极高时（无人判为高危）为 0，取到极低时（全部判为高危）回落到 treat-all。
    """
    positive = risk >= threshold
    n = len(risk)
    if positive.sum() == 0 or positive.sum() == n:
        return np.nan
    f_high = 1.0 - km_survival(times[positive], events[positive], horizon)
    s_high = 1.0 - f_high
    w = threshold / (1.0 - threshold)
    return float(positive.mean() * (f_high - s_high * w))


def net_benefit_binary(predicted: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """二分类结局的净获益。"""
    positive = predicted >= threshold
    n = len(labels)
    tp = float(((labels == 1) & positive).sum())
    fp = float(((labels == 0) & positive).sum())
    return float(tp / n - fp / n * threshold / (1.0 - threshold))


def logistic_probability(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """单变量 logistic 回归给出响应概率（两类签名同等处理）。"""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(values, dtype=float).reshape(-1, 1)
    fit = LogisticRegression(max_iter=1000).fit(x, labels)
    return fit.predict_proba(x)[:, 1]


def survival_curves(config, log, horizon: float, n_boot: int) -> tuple:
    from lifelines import CoxPHFitter

    from pancancer_niche.data import cohorts as coh
    from pancancer_niche.modeling import signature as sig

    model = sig.load_model(config.atlas_processed_dir() / "niche_score_model.json")
    cohort = coh.load_cohort(config, "METABRIC")
    expr, survival = cohort["expr"], cohort["survival"]
    score = sig.fit_score(expr, model["coefs"])

    frame = survival.copy()
    frame["score"] = score.reindex(frame.index)
    frame["stage"] = pd.to_numeric(frame["stage"], errors="coerce")
    frame["grade"] = pd.to_numeric(frame["grade"], errors="coerce")
    keep = (frame["os_time"] > 0) & frame["score"].notna() & frame["stage"].notna() & frame["grade"].notna()
    frame = frame[keep]
    log.info("METABRIC 5 年 DCA 分析集 n=%d，事件 %d", len(frame), int(frame["os_event"].sum()))

    times = frame["os_time"].values.astype(float)
    events = frame["os_event"].values.astype(int)

    fits = {}
    for name, cols in (("clinical", ["stage", "grade"]), ("full", ["stage", "grade", "score"])):
        cph = CoxPHFitter()
        cph.fit(frame[cols + ["os_time", "os_event"]], duration_col="os_time", event_col="os_event")
        sf = cph.predict_survival_function(frame[cols], times=[horizon])
        risk_5y = 1.0 - sf.iloc[0].values
        fits[name] = {"fitter": cph, "risk": risk_5y}
        log.info("%s 模型 5 年事件风险：中位 %.3f", name, float(np.median(risk_5y)))

    s_all = km_survival(times, events, horizon)
    prevalence = 1.0 - s_all
    thresholds = np.round(np.arange(0.10, 0.505, 0.05), 2)

    rows = []
    for pt in thresholds:
        nb_full = net_benefit_survival(fits["full"]["risk"], times, events, pt, horizon)
        nb_clin = net_benefit_survival(fits["clinical"]["risk"], times, events, pt, horizon)
        nb_all = prevalence - s_all * pt / (1.0 - pt)
        rows.append({"horizon_months": horizon, "threshold": float(pt),
                     "nb_clinical": nb_clin, "nb_full": nb_full,
                     "delta_nb": (nb_full - nb_clin) if np.isfinite(nb_full) and np.isfinite(nb_clin) else np.nan,
                     "nb_treat_all": nb_all, "nb_treat_none": 0.0})
    curves = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    boot_rows = []
    for pt in (0.15, 0.20, 0.25, 0.30, 0.35):
        deltas = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(frame), len(frame))
            a = net_benefit_survival(fits["clinical"]["risk"][idx], times[idx], events[idx], pt, horizon)
            b = net_benefit_survival(fits["full"]["risk"][idx], times[idx], events[idx], pt, horizon)
            if np.isfinite(a) and np.isfinite(b):
                deltas.append(b - a)
        deltas = np.array(deltas)
        boot_rows.append({"horizon_months": horizon, "threshold": pt,
                          "delta_nb": float(curves.loc[curves["threshold"] == pt, "delta_nb"].iloc[0]),
                          "delta_ci_low": float(np.percentile(deltas, 2.5)),
                          "delta_ci_high": float(np.percentile(deltas, 97.5)),
                          "n_bootstrap": int(len(deltas))})
        log.info("阈值 %.2f：ΔNB=%.4f (95%%CI %.4f 至 %.4f)", pt, boot_rows[-1]["delta_nb"],
                 boot_rows[-1]["delta_ci_low"], boot_rows[-1]["delta_ci_high"])
    return curves, pd.DataFrame(boot_rows), fits, frame, prevalence


def icb_curves(config, log, cohort_ids) -> pd.DataFrame:
    from pancancer_niche.data import bulk
    from pancancer_niche.data import cohorts as coh
    from pancancer_niche.modeling import signature as sig

    model = sig.load_model(config.atlas_processed_dir() / "niche_score_model.json")
    tables = config.results_dir("tables")
    rows = []
    thresholds = np.round(np.arange(0.10, 0.905, 0.10), 2)
    for cohort_id in cohort_ids:
        try:
            cohort = coh.load_cohort(config, cohort_id)
        except FileNotFoundError:
            log.warning("%s 未下载，跳过", cohort_id)
            continue
        expr, labels = cohort["expr"], cohort["response"]
        if labels is None or len(labels) == 0:
            continue
        score = sig.fit_score(expr, model["coefs"])
        common = score.index.intersection(labels.index)
        base = bulk.ssgsea_score(expr[common], bulk.BUILTIN_SIGNATURES)
        y = labels.loc[common].values.astype(int)

        inc_path = tables / ("icb_incremental_%s.tsv" % cohort_id)
        pick = None
        if inc_path.exists():
            inc = pd.read_csv(inc_path, sep="\t")
            auc_col = "auc" if "auc" in inc.columns else [c for c in inc.columns if "auc" in c.lower()][0]
            inc = inc[inc[auc_col].notna()]
            inc = inc[inc[inc.columns[0]].astype(str) != "niche_score"]
            if not inc.empty:
                pick = str(inc.sort_values(auc_col, ascending=False).iloc[0][inc.columns[0]])
        if pick is None or pick not in base.columns:
            pick = base.columns[0]
        p_niche = logistic_probability(score.loc[common].values, y)
        p_base = logistic_probability(base[pick].values, y)
        for pt in thresholds:
            rows.append({"cohort": cohort_id, "n": int(len(y)),
                         "threshold": float(pt),
                         "nb_niche": net_benefit_binary(p_niche, y, pt),
                         "nb_baseline": net_benefit_binary(p_base, y, pt),
                         "baseline_signature": pick,
                         "nb_treat_all": float(y.mean() - (1 - y.mean()) * pt / (1 - pt))})
        log.info("%s: n=%d，阳性对照签名 %s", cohort_id, len(y), pick)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="生态位评分的决策曲线")
    ap.add_argument("--horizon", type=float, default=60.0, help="生存型 DCA 时间点（月），默认 60")
    ap.add_argument("--bootstrap", type=int, default=1000, help="ΔNB 的 bootstrap 次数")
    ap.add_argument("--icb", nargs="*",
                    default=["GSE91061_icb", "GSE78220_icb", "GSE126044_icb", "GSE135222_icb"])
    args = ap.parse_args()

    cfg, log = bootstrap("10_decision_curve")
    from pancancer_niche.io_utils import write_table

    tables = cfg.results_dir("tables")
    curves, boot, _fits, _frame, prevalence = survival_curves(cfg, log, args.horizon, args.bootstrap)
    write_table(curves.to_dict("records"), tables / "decision_curve_metabric.tsv")
    write_table(boot.to_dict("records"), tables / "decision_curve_metabric_delta.tsv")
    log.info("METABRIC 5 年事件率 %.3f；最大 ΔNB %.4f", prevalence, float(curves["delta_nb"].max()))

    icb = icb_curves(cfg, log, args.icb)
    if not icb.empty:
        write_table(icb.to_dict("records"), tables / "decision_curve_icb.tsv")
        wide = icb.melt(id_vars=["cohort", "n", "threshold", "baseline_signature", "nb_treat_all"],
                        value_vars=["nb_niche", "nb_baseline"], var_name="model", value_name="nb")
        best = wide.sort_values("nb", ascending=False).groupby(["cohort", "model"]).head(1)
        log.info("各队列净获益峰值:\n%s", best[["cohort", "model", "threshold", "nb"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




