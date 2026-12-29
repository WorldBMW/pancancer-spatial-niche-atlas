"""12 条件价值：预设在哪些条件下生态位评分才有增量。

预注册的五个边界条件（先定条件、后看结果，不做事后挑选）：

1. 免疫浸润（CD8A + CXCL9 + CXCL10 的样本内 z 均值，高/低）；
2. 增殖程序（MKI67 + TOP2A + BIRC5）；
3. 成纤维/ECM 程序（COL1A1 + POSTN + TGFB1），即评分权重最高的那一类状态；
4. 分期（I–II / III–IV）；
5. 分级（1–2 / 3）。

每个条件下报告：分层内临床模型（分期+分级）与加载评分模型的 C-index、ΔC 及其
1,000 次 bootstrap 区间，以及评分×分层交互项的似然比检验 p。ICB 侧报告按
IFN-γ 签名中位数分层后评分的 AUC 与交互 p。

运行::

    python scripts/12_conditional_value.py
    python scripts/12_conditional_value.py --bootstrap 1000

输出
    results/tables/conditional_value_metabric.tsv
    results/tables/conditional_value_icb.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

IMMUNE_GENES = ["CD8A", "CXCL9", "CXCL10"]
PROLIF_GENES = ["MKI67", "TOP2A", "BIRC5"]
ECM_GENES = ["COL1A1", "POSTN", "TGFB1"]
INTERACTION_STRATA = ["immune", "proliferation", "ecm", "stage", "grade"]


def zscore(frame: pd.DataFrame, genes) -> pd.Series:
    present = [g for g in genes if g in frame.index]
    if not present:
        return pd.Series(np.nan, index=frame.columns)
    sub = frame.loc[present]
    mean = sub.mean(axis=1).values.reshape(-1, 1)
    sd = sub.std(axis=1).values.reshape(-1, 1)
    sd[sd == 0] = np.nan
    z = pd.DataFrame((sub.values - mean) / sd, index=sub.index, columns=sub.columns)
    return z.mean(axis=0)


def cindex(times, events, risk) -> float:
    from lifelines.utils import concordance_index

    return float(concordance_index(times, -np.asarray(risk), events))


def fit_cox(frame: pd.DataFrame, cols):
    from lifelines import CoxPHFitter

    cph = CoxPHFitter()
    cph.fit(frame[cols + ["os_time", "os_event"]], duration_col="os_time", event_col="os_event")
    return cph


def interaction_p(frame: pd.DataFrame, strat_col: str) -> float:
    """评分×分层交互项的似然比检验。"""
    from scipy.stats import chi2

    data = frame.copy()
    data["strat"] = (data[strat_col]).astype(float)
    if strat_col == "stage_late":
        base = ["grade", "score", "strat"]
    elif strat_col == "grade_high":
        base = ["stage", "score", "strat"]
    else:
        base = ["stage", "grade", "score", "strat"]
    full = data[base + ["os_time", "os_event"]].copy()
    full["score_x_strat"] = full["score"] * full["strat"]
    fit_full = fit_cox(full, base + ["score_x_strat"])
    fit_red = fit_cox(full.drop(columns=["score_x_strat"]), base)
    lr = 2.0 * (fit_full.log_likelihood_ - fit_red.log_likelihood_)
    return float(chi2.sf(max(lr, 0.0), 1))


def clinical_cols(part: pd.DataFrame) -> list:
    """分层内保留非常量、非全缺失的临床协变量。"""
    cols = []
    for col in ("stage", "grade"):
        if part[col].nunique() > 1:
            cols.append(col)
    return cols or ["stage"]


def metabric(config, log, n_boot: int) -> pd.DataFrame:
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
    frame = frame[(frame["os_time"] > 0) & frame["score"].notna() & frame["stage"].notna() & frame["grade"].notna()]

    frame["immune"] = zscore(expr[frame.index], IMMUNE_GENES).values
    frame["proliferation"] = zscore(expr[frame.index], PROLIF_GENES).values
    frame["ecm"] = zscore(expr[frame.index], ECM_GENES).values
    for col in ("immune", "proliferation", "ecm"):
        frame[col + "_high"] = (frame[col] > frame[col].median()).astype(int)
    frame["stage_late"] = (frame["stage"] >= 3).astype(int)
    frame["grade_high"] = (frame["grade"] >= 3).astype(int)
    log.info("METABRIC 条件分析集 n=%d，事件 %d", len(frame), int(frame["os_event"].sum()))

    strata = {
        "immune": (frame["immune_high"], "immune-high vs low"),
        "proliferation": (frame["proliferation_high"], "proliferation-high vs low"),
        "ecm": (frame["ecm_high"], "ECM-high vs low"),
        "stage": (frame["stage_late"], "stage III-IV vs I-II"),
        "grade": (frame["grade_high"], "grade 3 vs 1-2"),
    }

    rng = np.random.default_rng(0)
    rows = []
    for key in INTERACTION_STRATA:
        flag, label = strata[key]
        p_int = interaction_p(frame, key + ("_late" if key == "stage" else "_high" if key == "grade" else "_high"))
        for value, tag in ((0, "low"), (1, "high")):
            part = frame[flag == value]
            if len(part) < 40 or part["os_event"].sum() < 10:
                rows.append({"condition": label, "stratum": tag, "n": int(len(part)),
                             "events": int(part["os_event"].sum()), "c_clinical": np.nan,
                             "c_full": np.nan, "delta_c": np.nan, "ci_low": np.nan,
                             "ci_high": np.nan, "interaction_p": p_int})
                continue
            times = part["os_time"].values.astype(float)
            events = part["os_event"].values.astype(int)
            cols = clinical_cols(part)
            risk_clin = fit_cox(part, cols).predict_partial_hazard(part[cols]).values
            risk_full = fit_cox(part, cols + ["score"]).predict_partial_hazard(part[cols + ["score"]]).values
            c_clin, c_full = cindex(times, events, risk_clin), cindex(times, events, risk_full)

            deltas = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(part), len(part))
                if events[idx].sum() < 10:
                    continue
                try:
                    a = cindex(times[idx], events[idx], risk_clin[idx])
                    b = cindex(times[idx], events[idx], risk_full[idx])
                except ZeroDivisionError:
                    continue
                deltas.append(b - a)
            deltas = np.array(deltas)
            rows.append({"condition": label, "stratum": tag, "n": int(len(part)),
                         "events": int(part["os_event"].sum()),
                         "c_clinical": round(c_clin, 4), "c_full": round(c_full, 4),
                         "delta_c": round(c_full - c_clin, 4),
                         "ci_low": round(float(np.percentile(deltas, 2.5)), 4) if len(deltas) else np.nan,
                         "ci_high": round(float(np.percentile(deltas, 97.5)), 4) if len(deltas) else np.nan,
                         "interaction_p": round(p_int, 4)})
            log.info("%s | %s: n=%d, C %.3f -> %.3f (ΔC %+.3f), 交互 p=%.3f",
                     label, tag, len(part), c_clin, c_full, c_full - c_clin, p_int)
    return pd.DataFrame(rows)


def icb(config, log, cohort_ids) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from scipy.stats import chi2

    from pancancer_niche.data import bulk
    from pancancer_niche.data import cohorts as coh
    from pancancer_niche.modeling import signature as sig

    model = sig.load_model(config.atlas_processed_dir() / "niche_score_model.json")
    rows = []
    for cohort_id in cohort_ids:
        try:
            cohort = coh.load_cohort(config, cohort_id)
        except FileNotFoundError:
            log.warning("%s 未下载，跳过", cohort_id)
            continue
        labels = cohort["response"]
        if labels is None or len(labels) == 0:
            continue
        expr = cohort["expr"]
        score = sig.fit_score(expr, model["coefs"])
        common = score.index.intersection(labels.index)
        if len(common) < 20:
            continue
        infl = zscore(expr[common], [g for g in bulk.BUILTIN_SIGNATURES["IFN_GAMMA"]]) 
        high = (infl > infl.median()).astype(int).values
        y = labels.loc[common].values.astype(int)
        s = score.loc[common].values

        x = np.column_stack([s, high, s * high])
        fit = LogisticRegression(max_iter=1000).fit(x, y)
        fit_main = LogisticRegression(max_iter=1000).fit(np.column_stack([s, high]), y)
        def loglik(m, xx):
            p = np.clip(m.predict_proba(xx)[:, 1], 1e-9, 1 - 1e-9)
            return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        lr = 2.0 * (loglik(fit, x) - loglik(fit_main, np.column_stack([s, high])))
        p_int = float(chi2.sf(max(lr, 0.0), 1))

        for tag, mask in (("inflamed", high == 1), ("non-inflamed", high == 0)):
            if mask.sum() < 10 or len(set(y[mask])) < 2:
                auc = np.nan
            else:
                auc = float(roc_auc_score(y[mask], s[mask]))
            rows.append({"cohort": cohort_id.replace("_icb", ""), "n": int(mask.sum()),
                         "responders": int(y[mask].sum()), "auc_score": round(auc, 4) if auc == auc else np.nan,
                         "stratum": tag, "interaction_p": round(p_int, 4)})
        log.info("%s: 交互 p=%.3f", cohort_id, p_int)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="生态位评分的预设边界条件")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--icb", nargs="*",
                    default=["GSE91061_icb", "GSE78220_icb", "GSE126044_icb", "GSE135222_icb"])
    args = ap.parse_args()

    cfg, log = bootstrap("12_conditional_value")
    from pancancer_niche.io_utils import write_table

    tables = cfg.results_dir("tables")
    met = metabric(cfg, log, args.bootstrap)
    conds = met.drop_duplicates("condition")[["condition", "interaction_p"]].reset_index(drop=True)
    pvals = conds["interaction_p"].values
    order = np.argsort(pvals)
    m = len(pvals)
    q = np.empty(m)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, pvals[idx] * m / k)
        q[idx] = prev
    conds["q_value"] = np.round(q, 4)
    met = met.merge(conds[["condition", "q_value"]], on="condition", how="left")
    write_table(met.to_dict("records"), tables / "conditional_value_metabric.tsv")
    log.info("交互检验 BH q：%s", conds.to_dict("records"))
    log.info("有 CI 排除 0 的分层：%d", int(((met["ci_low"] > 0) | (met["ci_high"] < 0)).sum()))

    icb_tab = icb(cfg, log, args.icb)
    if not icb_tab.empty:
        write_table(icb_tab.to_dict("records"), tables / "conditional_value_icb.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
