"""生存分析：Cox 回归、LASSO-Cox、KM 曲线、C-index、时间依赖 AUC、按癌种分层评估。

优先使用 lifelines（CoxPHFitter 支持 L1 惩罚），缺失时回退 statsmodels PHReg 完成基础 Cox；
所有指标函数都用 numpy 实现，避免对 scikit-survival 的额外依赖。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- 基础统计量


def km_estimator(times: Sequence[float], events: Sequence[int]) -> pd.DataFrame:
    """Kaplan-Meier 生存曲线。"""
    df = pd.DataFrame({"time": np.asarray(times, float), "event": np.asarray(events, int)})
    df = df.dropna().sort_values("time")
    surv = 1.0
    rows = []
    for t, group in df.groupby("time"):
        d = int(group["event"].sum())
        at_risk = int((df["time"] >= t).sum())
        if at_risk == 0:
            continue
        if d:
            surv *= (1.0 - d / at_risk)
        rows.append({"time": float(t), "n_risk": at_risk, "n_event": d, "survival": surv})
    return pd.DataFrame(rows)


def logrank_test(times: Sequence[float], events: Sequence[int], groups: Sequence) -> Dict[str, float]:
    """两组及以上 log-rank 检验。"""
    df = pd.DataFrame({"time": np.asarray(times, float), "event": np.asarray(events, int),
                       "group": np.asarray(groups)}).dropna()
    uniq = sorted(df["group"].unique())
    if len(uniq) < 2:
        return {"chi2": np.nan, "p": np.nan, "df": 0}
    observed = np.zeros(len(uniq))
    expected = np.zeros(len(uniq))
    variance = np.zeros((len(uniq), len(uniq)))
    for t in np.sort(df["time"].unique()):
        at_risk = df["time"] >= t
        n_risk = int(at_risk.sum())
        if n_risk < 2:
            continue
        events_t = (df["time"] == t) & (df["event"] == 1)
        d_total = int(events_t.sum())
        if d_total == 0:
            continue
        for gi, g in enumerate(uniq):
            n_g = int((at_risk & (df["group"] == g)).sum())
            d_g = int((events_t & (df["group"] == g)).sum())
            observed[gi] += d_g
            expected[gi] += d_total * n_g / n_risk
            for gj, g2 in enumerate(uniq):
                n_g2 = int((at_risk & (df["group"] == g2)).sum())
                variance[gi, gj] += (d_total * (n_g / n_risk) * (n_g2 / n_risk)
                                     * (n_risk - d_total) / (n_risk - 1))
    o_minus_e = (observed - expected)[:-1]
    cov = variance[:-1, :-1]
    try:
        chi2 = float(o_minus_e @ np.linalg.pinv(cov) @ o_minus_e)
    except np.linalg.LinAlgError:
        return {"chi2": np.nan, "p": np.nan, "df": len(uniq) - 1}
    return {"chi2": chi2, "p": float(stats.chi2.sf(chi2, len(uniq) - 1)), "df": len(uniq) - 1}


def c_index(risk: Sequence[float], times: Sequence[float], events: Sequence[int]) -> float:
    """Harrell C-index：风险分越高、生存越短则一致性越高。"""
    risk = np.asarray(risk, float)
    times = np.asarray(times, float)
    events = np.asarray(events, int)
    ok = np.isfinite(risk) & np.isfinite(times)
    risk, times, events = risk[ok], times[ok], events[ok]
    concordant = comparable = 0
    for i in range(len(times)):
        if events[i] != 1:
            continue
        later = times > times[i]
        comparable += int(later.sum())
        concordant += int((risk[i] > risk[later]).sum())
        concordant += 0.5 * int((risk[i] == risk[later]).sum())
    return float(concordant) / float(comparable) if comparable else float("nan")


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """AUC 的秩公式实现，正确处理并列值。"""
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def time_dependent_auc(risk: Sequence[float], times: Sequence[float], events: Sequence[int],
                       horizons: Sequence[float] = (12, 36, 60)) -> Dict[str, float]:
    """累积/动态 AUC：以 t 时刻前是否发生事件为二分类标签（t 前删失样本剔除）。"""
    risk = np.asarray(risk, float)
    times = np.asarray(times, float)
    events = np.asarray(events, int)
    out: Dict[str, float] = {}
    for h in horizons:
        mask = (times > h) | ((times <= h) & (events == 1))
        label = ((times <= h) & (events == 1)).astype(int)[mask]
        out["AUC_%g" % h] = roc_auc(label, risk[mask])
    return out


# --------------------------------------------------------------------------- Cox


def _cox_fitter():
    try:
        from lifelines import CoxPHFitter
        return CoxPHFitter
    except ImportError:
        return None


def univariate_cox(df: pd.DataFrame, time_col: str, event_col: str,
                   covariates: Sequence[str]) -> pd.DataFrame:
    """逐变量单因素 Cox，输出 HR、95%CI 与 p 值。"""
    CoxPHFitter = _cox_fitter()
    rows = []
    for cov in covariates:
        data = df[[time_col, event_col, cov]].dropna()
        if data[cov].nunique() < 2 or len(data) < 20:
            continue
        data = data.copy()
        data[cov] = pd.to_numeric(data[cov], errors="coerce")
        data = data.dropna()
        if data[cov].nunique() < 2 or len(data) < 20:
            continue
        if CoxPHFitter is not None:
            cph = CoxPHFitter()
            try:
                cph.fit(data, duration_col=time_col, event_col=event_col)
                s = cph.summary.loc[cov]
                rows.append({"covariate": cov, "n": int(len(data)), "HR": float(np.exp(s["coef"])),
                             "lower": float(np.exp(s["coef lower 95%"])),
                             "upper": float(np.exp(s["coef upper 95%"])), "p": float(s["p"])})
            except Exception as exc:  # noqa: BLE001 - 收敛失败不阻断流程
                rows.append({"covariate": cov, "n": int(len(data)), "HR": np.nan, "lower": np.nan,
                             "upper": np.nan, "p": np.nan, "note": str(exc)[:80]})
        else:
            from statsmodels.duration.hazard_regression import PHReg
            res = PHReg(data[time_col].values, data[[cov]].values,
                        status=data[event_col].values).fit(disp=0)
            beta, se = float(res.params[0]), float(res.bse[0])
            rows.append({"covariate": cov, "n": int(len(data)), "HR": float(np.exp(beta)),
                         "lower": float(np.exp(beta - 1.96 * se)),
                         "upper": float(np.exp(beta + 1.96 * se)), "p": float(res.pvalues[0])})
    return pd.DataFrame(rows)


def multivariable_cox(df: pd.DataFrame, time_col: str, event_col: str,
                      covariates: Sequence[str]) -> Tuple[pd.DataFrame, float]:
    """多因素 Cox（含分期/分级/年龄等协变量），返回 (系数表, C-index)。"""
    CoxPHFitter = _cox_fitter()
    if CoxPHFitter is None:
        raise ImportError("多因素 Cox 需要 lifelines：pip install lifelines")
    data = df[[time_col, event_col] + list(covariates)].dropna()
    cph = CoxPHFitter()
    cph.fit(data, duration_col=time_col, event_col=event_col)
    table = pd.DataFrame({
        "covariate": cph.summary.index,
        "coef": cph.summary["coef"].values,
        "HR": np.exp(cph.summary["coef"].values),
        "lower": np.exp(cph.summary["coef lower 95%"].values),
        "upper": np.exp(cph.summary["coef upper 95%"].values),
        "p": cph.summary["p"].values,
    })
    return table, float(cph.concordance_index_)


def lasso_cox(X: pd.DataFrame, times: Sequence[float], events: Sequence[int],
              penalizer: float = 0.1, l1_ratio: float = 1.0) -> Dict[str, float]:
    """LASSO-Cox（弹性网，l1_ratio=1 即 LASSO），返回非零系数。"""
    CoxPHFitter = _cox_fitter()
    if CoxPHFitter is None:
        raise ImportError("LASSO-Cox 需要 lifelines：pip install lifelines")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    keep = X.std(axis=0) > 0
    X = X.loc[:, keep[keep].index]
    if X.shape[1] == 0:
        return {}
    data = X.copy()
    data["_time"] = np.asarray(times, float)
    data["_event"] = np.asarray(events, int)
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    cph.fit(data, duration_col="_time", event_col="_event")
    return {str(k): float(v) for k, v in cph.params_.items() if abs(float(v)) > 1e-8}


def cross_validated_lasso(X: pd.DataFrame, times: Sequence[float], events: Sequence[int],
                          penalizers: Sequence[float] = (0.001, 0.01, 0.05, 0.1, 0.2),
                          n_splits: int = 5, seed: int = 0) -> Tuple[float, Dict[str, float]]:
    """K 折交叉验证选 penalizer（以验证折 C-index 均值最大为准），返回最优惩罚与最终系数。

    若所有候选惩罚都把系数压到 0（样本量大或特征相关性高时常见），按 1/5 递减继续尝试，
    直到保留变量为止（下限 1e-5），避免流程因空模型中断。
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    folds = np.array_split(idx, int(n_splits))
    times = np.asarray(times, float)
    events = np.asarray(events, int)
    best_pen, best_score = None, -np.inf
    for pen in penalizers:
        scores = []
        for k in range(len(folds)):
            test = folds[k]
            train = np.concatenate([folds[i] for i in range(len(folds)) if i != k])
            try:
                coefs = lasso_cox(X.iloc[train], times[train], events[train], penalizer=pen)
            except Exception:  # noqa: BLE001
                continue
            if not coefs:
                continue
            risk = X.iloc[test][list(coefs)].values @ np.array(list(coefs.values()))
            scores.append(c_index(risk, times[test], events[test]))
        if scores and np.nanmean(scores) > best_score:
            best_pen, best_score = pen, float(np.nanmean(scores))
    pen = float(best_pen if best_pen is not None else np.median(np.asarray(penalizers, float)))
    coefs = lasso_cox(X, times, events, penalizer=pen)
    tries = 0
    while not coefs and pen > 1e-5 and tries < 6:
        pen /= 5.0
        coefs = lasso_cox(X, times, events, penalizer=pen)
        tries += 1
    return pen, coefs


# --------------------------------------------------------------------------- 分层评估


def performance(risk: Sequence[float], times: Sequence[float], events: Sequence[int],
                horizons: Sequence[float] = (12, 36, 60)) -> Dict[str, float]:
    """一次性给出 C-index 与多个时间点的 AUC。"""
    out = {"n": int(np.isfinite(np.asarray(risk, float)).sum()),
           "events": int(np.nansum(np.asarray(events, float)[np.isfinite(np.asarray(risk, float))])),
           "c_index": c_index(risk, times, events)}
    out.update(time_dependent_auc(risk, times, events, horizons=horizons))
    return out


def performance_by_cancer(risk: pd.Series, survival: pd.DataFrame, cohort: pd.Series,
                          horizons: Sequence[float] = (12, 36, 60),
                          min_samples: int = 30) -> pd.DataFrame:
    """按癌种分层评估（C-index / 时间依赖 AUC），样本量不足的癌种跳过并保留原因。"""
    rows = []
    for cancer in sorted(pd.unique(cohort.values)):
        samples = cohort[cohort == cancer].index
        sub = survival.reindex(samples).dropna(subset=["os_time", "os_event"])
        sub = sub[sub["os_time"] > 0]
        risk_sub = risk.reindex(sub.index)
        if len(sub) < min_samples:
            rows.append({"cancer": cancer, "n": int(len(sub)), "c_index": np.nan,
                         "note": "样本量不足 %d" % min_samples})
            continue
        row = {"cancer": cancer}
        row.update(performance(risk_sub.values, sub["os_time"].values, sub["os_event"].values, horizons))
        rows.append(row)
    return pd.DataFrame(rows)


def stratified_km(times: Sequence[float], events: Sequence[int], groups: Sequence,
                  cohort: Optional[Sequence] = None) -> pd.DataFrame:
    """分组 KM 曲线（可选按癌种再分层），返回长表。"""
    df = pd.DataFrame({"time": np.asarray(times, float), "event": np.asarray(events, int),
                       "group": np.asarray(groups)})
    if cohort is not None:
        df["cohort"] = np.asarray(cohort)
        parts = []
        for (c, g), sub in df.groupby(["cohort", "group"]):
            curve = km_estimator(sub["time"].values, sub["event"].values)
            curve["group"], curve["cohort"] = g, c
            parts.append(curve)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    parts = []
    for g, sub in df.groupby("group"):
        curve = km_estimator(sub["time"].values, sub["event"].values)
        curve["group"] = g
        parts.append(curve)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def logrank_by_cancer(survival: pd.DataFrame, groups: pd.Series, cohort: pd.Series) -> pd.DataFrame:
    """按癌种分别做 log-rank 检验。"""
    rows = []
    for cancer in sorted(pd.unique(cohort.values)):
        samples = cohort[cohort == cancer].index
        sub = survival.reindex(samples).dropna(subset=["os_time", "os_event"])
        g = groups.reindex(sub.index)
        ok = g.notna()
        if ok.sum() < 10 or g[ok].nunique() < 2:
            rows.append({"cancer": cancer, "n": int(ok.sum()), "chi2": np.nan, "p": np.nan})
            continue
        res = logrank_test(sub["os_time"].values[ok.values], sub["os_event"].values[ok.values],
                           g[ok].values)
        rows.append({"cancer": cancer, "n": int(ok.sum()), **res})
    return pd.DataFrame(rows)


def summarize_auc_table(perf: pd.DataFrame) -> pd.DataFrame:
    """把分层性能表压成一行汇总（均值/中位/最小），便于写进 run json。"""
    if perf.empty:
        return perf
    numeric = perf.select_dtypes(include=[np.number])
    out = {col: {"mean": float(np.nanmean(numeric[col])), "min": float(np.nanmin(numeric[col])),
                 "max": float(np.nanmax(numeric[col]))}
           for col in numeric.columns if col != "n"}
    return pd.DataFrame(out).T.reset_index().rename(columns={"index": "metric"})
