"""Clinical evaluation metrics.

The challenge utility is computed exactly as in the official
`evaluate_sepsis_score.py` (Reyna et al., Crit Care Med 2020), but vectorised:
for each row we precompute the utility of predicting 1 and of predicting 0, so a
threshold sweep is a single `np.where`. tests/test_metrics.py checks the result
against a line-by-line port of the official loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import DT_EARLY, DT_LATE, DT_OPTIMAL, MAX_U_TP, MIN_U_FN, U_FP, U_TN


# ----------------------------------------------------------------------------- utility
def official_patient_utility(labels, predictions, dt_early=DT_EARLY, dt_optimal=DT_OPTIMAL,
                             dt_late=DT_LATE, max_u_tp=MAX_U_TP, min_u_fn=MIN_U_FN, u_fp=U_FP, u_tn=U_TN):
    """Direct port of compute_prediction_utility() from the official scorer
    (github.com/physionetchallenges/evaluation-2019, evaluate_sepsis_score.py), reference only."""
    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")
    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)  # verbatim from the official scorer
    b_3 = -m_3 * dt_optimal
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return np.sum(u)


def official_normalized_utility(label_list, pred_list) -> float:
    """Official normalisation, looping over patients (slow; used in tests)."""
    obs = best = inact = 0.0
    for y, p in zip(label_list, pred_list):
        y = np.asarray(y)
        n = len(y)
        bp = np.zeros(n)
        if np.any(y):
            ts = np.argmax(y) - DT_OPTIMAL
            bp[max(0, ts + DT_EARLY): min(ts + DT_LATE + 1, n)] = 1
        obs += official_patient_utility(y, np.asarray(p))
        best += official_patient_utility(y, bp)
        inact += official_patient_utility(y, np.zeros(n))
    return (obs - inact) / (best - inact)


@dataclass
class UtilityTable:
    u_pos: np.ndarray  # utility if this row is predicted positive
    u_neg: np.ndarray  # utility if predicted negative
    u_best: np.ndarray  # utility of the official optimal prediction, per row
    best: float
    inaction: float


def utility_table(t: np.ndarray, t_sepsis: np.ndarray, is_septic: np.ndarray) -> UtilityTable:
    """Row-wise utilities. t = hour index, t_sepsis = first label + 6 (NaN if non-septic)."""
    t = np.asarray(t, float)
    sep = np.asarray(is_septic).astype(bool)
    ts = np.where(sep, np.asarray(t_sepsis, float), np.inf)
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b3 = -m3 * DT_OPTIMAL
    d = t - ts
    inwin = t <= ts + DT_LATE
    with np.errstate(invalid="ignore"):
        tp = np.where(d <= DT_OPTIMAL, np.maximum(m1 * d + b1, U_FP), m2 * d + b2)
        fn = np.where(d <= DT_OPTIMAL, 0.0, m3 * d + b3)
    u_pos = np.where(sep, np.where(inwin, tp, 0.0), U_FP)
    u_neg = np.where(sep, np.where(inwin, fn, 0.0), U_TN)
    # best = official "optimal predictions": positive on [ts+dt_early, ts+dt_late]
    best_pred = sep & (d >= DT_EARLY) & (d <= DT_LATE)
    u_best = np.where(best_pred, u_pos, u_neg)
    return UtilityTable(u_pos, u_neg, u_best, float(u_best.sum()), float(u_neg.sum()))


def subset_utility(tab: UtilityTable, pred: np.ndarray, idx: np.ndarray) -> float:
    """Normalised utility restricted to rows idx (used for patient bootstrap)."""
    obs = np.where(pred[idx], tab.u_pos[idx], tab.u_neg[idx]).sum()
    ina = tab.u_neg[idx].sum(); best = tab.u_best[idx].sum()
    return float((obs - ina) / (best - ina))


def normalized_utility(tab: UtilityTable, pred: np.ndarray) -> float:
    obs = float(np.where(pred, tab.u_pos, tab.u_neg).sum())
    return (obs - tab.inaction) / (tab.best - tab.inaction)


def best_threshold(tab: UtilityTable, score: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float]:
    if grid is None:
        grid = np.unique(np.quantile(score, np.linspace(0.5, 0.995, 200)))
    vals = [normalized_utility(tab, score >= g) for g in grid]
    i = int(np.argmax(vals))
    return float(grid[i]), float(vals[i])


# ----------------------------------------------------------------------------- discrimination
def auroc(y, s) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def auprc(y, s) -> float:
    return float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


# ----------------------------------------------------------------------------- calibration
def calibration_curve_q(y, p, n_bins: int = 10):
    """Quantile-binned reliability curve: (mean predicted, observed rate, count)."""
    p = np.asarray(p); y = np.asarray(y)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    mp = np.array([p[idx == i].mean() for i in range(len(edges) - 1)])
    ob = np.array([y[idx == i].mean() for i in range(len(edges) - 1)])
    n = np.array([(idx == i).sum() for i in range(len(edges) - 1)])
    return mp, ob, n


def ece(y, p, n_bins: int = 10) -> float:
    mp, ob, n = calibration_curve_q(y, p, n_bins)
    return float(np.sum(n * np.abs(mp - ob)) / np.sum(n))


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic recalibration: logit(P(y)) = a + b * logit(p). Ideal a=0, b=1."""
    from sklearn.linear_model import LogisticRegression
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    slope = float(m.coef_[0, 0])
    # calibration-in-the-large: intercept with slope fixed at 1 (offset model)
    from scipy.optimize import minimize_scalar
    yy = np.asarray(y, float)
    f = lambda a: -np.sum(yy * (a + lp[:, 0]) - np.logaddexp(0, a + lp[:, 0]))
    intercept = float(minimize_scalar(f, bounds=(-10, 10), method="bounded").x)
    return slope, intercept


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


# ----------------------------------------------------------------------------- decision curve
def net_benefit(y, p, thresholds):
    y = np.asarray(y); p = np.asarray(p); n = len(y); prev = y.mean()
    nb, nb_all = [], []
    for pt in thresholds:
        pos = p >= pt
        tp = np.sum(pos & (y == 1)); fp = np.sum(pos & (y == 0))
        w = pt / (1 - pt)
        nb.append(tp / n - fp / n * w)
        nb_all.append(prev - (1 - prev) * w)
    return np.array(nb), np.array(nb_all)


# ----------------------------------------------------------------------------- operational
def alert_stats(pid, t, alert, is_septic, t_sepsis, refractory_h: int = 0):
    """Patient-level operational metrics for a binary alert stream.

    refractory_h > 0 suppresses re-alerts for that many hours after an alert
    (a common deployment pattern). Sensitivity = septic patients alerted at or
    before onset; lead time = onset - first alert (hours), among detected.
    """
    import pandas as pd
    d = pd.DataFrame({"pid": pid, "t": t, "a": alert.astype(bool), "sep": is_septic, "ts": t_sepsis})
    if refractory_h > 0:
        fired = np.zeros(len(d), bool)
        last = {}
        for i, (p, tt, a) in enumerate(zip(d.pid.values, d.t.values, d.a.values)):
            if a and (p not in last or tt - last[p] >= refractory_h):
                fired[i] = True; last[p] = tt
        d["a"] = fired
    days = len(d) / 24.0
    pre = d[(d.sep == 1) & (d.t <= d.ts)]
    first = pre[pre.a].groupby("pid").t.min()
    septic_ids = d.loc[d.sep == 1, "pid"].unique()
    sens = len(first) / max(len(septic_ids), 1)
    lead = (pre.groupby("pid").ts.first().loc[first.index] - first).values
    non = d[d.sep == 0]
    fp_patients = non.groupby("pid").a.any().mean() if len(non) else np.nan
    return {
        "alerts_per_patient_day": float(d.a.sum() / days),
        "patient_sensitivity_by_onset": float(sens),
        "median_lead_h": float(np.median(lead)) if len(lead) else np.nan,
        "iqr_lead_h": (float(np.percentile(lead, 25)), float(np.percentile(lead, 75))) if len(lead) else (np.nan, np.nan),
        "nonseptic_patients_alerted": float(fp_patients),
        "ppv_patient": float(len(first) / max(len(first) + non.groupby("pid").a.any().sum(), 1)),
    }


def threshold_for_patient_sensitivity(pid, t, score, is_septic, t_sepsis, target: float = 0.8) -> float:
    """Highest threshold at which `target` of septic patients are alerted by onset."""
    import pandas as pd
    d = pd.DataFrame({"pid": pid, "t": t, "s": score, "sep": is_septic, "ts": t_sepsis})
    pre = d[(d.sep == 1) & (d.t <= d.ts)]
    mx = pre.groupby("pid").s.max().values
    # septic patients with no pre-onset rows can never be detected; they count as misses
    n_sep = d.loc[d.sep == 1, "pid"].nunique()
    k = int(np.ceil(target * n_sep))
    mx = np.sort(mx)[::-1]
    return float(mx[min(k, len(mx)) - 1])


# ----------------------------------------------------------------------------- bootstrap
def patient_bootstrap(pid: np.ndarray, fn, n_boot: int = 200, seed: int = 0):
    """Percentile CI by resampling patients. fn(row_index_array) -> float."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pid, return_inverse=True)
    rows_by = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_by[i] for i in pick])
        vals.append(fn(idx))
    vals = np.array(vals)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
