"""Causal feature engineering.

Every expression is evaluated per patient over rows sorted by `t`, using only
current and past rows (forward fill, trailing windows, cumulative sums, shifts
by +1). tests/test_leakage.py enforces this: features computed on a truncated
history must equal features computed on the full stay.

Feature families
  * LOCF value, time since last measurement, number of measurements so far,
    "measured this hour" indicator, change since previous measurement;
  * trailing 6/12/24 h mean, std, min, max and OLS slope for core vitals;
  * clinical scores: qSOFA (2 of 3 criteria; mentation not recorded),
    partial SOFA (resp via SpO2/FiO2, coagulation, liver, cardiovascular, renal)
    and its rise over the trailing 24 h, NEWS2-style score;
  * derived physiology: shock index, pulse pressure, BUN/creatinine, SpO2/FiO2;
  * demographics and time: age, sex, ICU unit, hospital-to-ICU time, ICU hour.
"""
from __future__ import annotations

import polars as pl

from .config import DYNAMIC, LABS, PID, T, TREND_VARS, VITALS, WINDOWS

NEVER = 999.0  # "never measured so far" sentinel for time-since-last


def _locf(c: str) -> pl.Expr:
    return pl.col(c).forward_fill().over(PID)


def measurement_features() -> list[pl.Expr]:
    ex: list[pl.Expr] = []
    for c in DYNAMIC:
        last_t = pl.when(pl.col(c).is_not_null()).then(pl.col(T)).otherwise(None).forward_fill().over(PID)
        ex += [
            _locf(c).alias(f"{c}"),
            (pl.col(T) - last_t).fill_null(NEVER).cast(pl.Float32).alias(f"{c}__tsl"),
            pl.col(c).is_not_null().cast(pl.Int16).cum_sum().over(PID).cast(pl.Float32).alias(f"{c}__n"),
            pl.col(c).is_not_null().cast(pl.Float32).alias(f"{c}__obs"),
        ]
    return ex


def delta_features() -> list[pl.Expr]:
    """Last value minus the previous *measured* value (causal)."""
    ex = []
    for c in LABS + ["Temp"]:
        locf = pl.col(c).forward_fill()
        prev = pl.when(pl.col(c).is_not_null()).then(locf.shift(1)).otherwise(None).forward_fill()
        ex.append((locf - prev).over(PID).alias(f"{c}__delta"))
    return ex


def trend_features() -> list[pl.Expr]:
    ex = []
    for c in TREND_VARS:
        x = pl.col(c)  # already LOCF-filled at this stage
        for w in WINDOWS:
            mean = x.rolling_mean(w, min_samples=1).over(PID)
            ex += [
                mean.alias(f"{c}__mean{w}"),
                x.rolling_std(w, min_samples=2).over(PID).alias(f"{c}__std{w}"),
                x.rolling_min(w, min_samples=1).over(PID).alias(f"{c}__min{w}"),
                x.rolling_max(w, min_samples=1).over(PID).alias(f"{c}__max{w}"),
            ]
            # OLS slope over the trailing window: cov(t, x) / var(t)
            # time is masked where x is missing so every moment uses the same points
            xf = x.cast(pl.Float64)
            tt = pl.when(xf.is_not_null()).then(pl.col(T).cast(pl.Float64)).otherwise(None)
            m_xt = (xf * tt).rolling_mean(w, min_samples=3).over(PID)
            m_x = xf.rolling_mean(w, min_samples=3).over(PID)
            m_t = tt.rolling_mean(w, min_samples=3).over(PID)
            m_tt = (tt * tt).rolling_mean(w, min_samples=3).over(PID)
            ex.append(((m_xt - m_x * m_t) / (m_tt - m_t * m_t)).cast(pl.Float32).alias(f"{c}__slope{w}"))
    return ex


def _pts(expr: pl.Expr, cuts: list[tuple[str, float, int]]) -> pl.Expr:
    """Piecewise points: list of (op, threshold, points) checked in order."""
    out = pl.lit(0)
    for op, thr, p in reversed(cuts):
        cond = {"<": expr < thr, "<=": expr <= thr, ">=": expr >= thr, ">": expr > thr}[op]
        out = pl.when(cond).then(pl.lit(p)).otherwise(out)
    return pl.when(expr.is_null()).then(pl.lit(0)).otherwise(out)


def score_features() -> list[pl.Expr]:
    sf = pl.col("O2Sat") / pl.when(pl.col("FiO2") > 1).then(pl.col("FiO2") / 100).otherwise(pl.col("FiO2"))
    sofa_resp = _pts(sf, [("<", 148, 4), ("<", 232, 3), ("<", 316, 2), ("<", 400, 1)])
    sofa_coag = _pts(pl.col("Platelets"), [("<", 20, 4), ("<", 50, 3), ("<", 100, 2), ("<", 150, 1)])
    sofa_liver = _pts(pl.col("Bilirubin_total"), [(">=", 12, 4), (">=", 6, 3), (">=", 2, 2), (">=", 1.2, 1)])
    sofa_cardio = _pts(pl.col("MAP"), [("<", 70, 1)])
    sofa_renal = _pts(pl.col("Creatinine"), [(">=", 5, 4), (">=", 3.5, 3), (">=", 2, 2), (">=", 1.2, 1)])
    sofa = sofa_resp + sofa_coag + sofa_liver + sofa_cardio + sofa_renal
    qsofa = (pl.col("Resp") >= 22).fill_null(False).cast(pl.Int8) + (pl.col("SBP") <= 100).fill_null(False).cast(pl.Int8)
    news = (
        _pts(pl.col("Resp"), [("<=", 8, 3), ("<=", 11, 1), ("<=", 20, 0), ("<=", 24, 2), (">", 24, 3)])
        + _pts(pl.col("O2Sat"), [("<=", 91, 3), ("<=", 93, 2), ("<=", 95, 1)])
        + _pts(pl.col("FiO2"), [(">", 0.21, 2)])
        + _pts(pl.col("Temp"), [("<=", 35, 3), ("<=", 36, 1), ("<=", 38, 0), ("<=", 39, 1), (">", 39, 2)])
        + _pts(pl.col("SBP"), [("<=", 90, 3), ("<=", 100, 2), ("<=", 110, 1), ("<=", 219, 0), (">", 219, 3)])
        + _pts(pl.col("HR"), [("<=", 40, 3), ("<=", 50, 1), ("<=", 90, 0), ("<=", 110, 1), ("<=", 130, 2), (">", 130, 3)])
    )
    return [
        sofa_resp.alias("sofa_resp"), sofa_coag.alias("sofa_coag"), sofa_liver.alias("sofa_liver"),
        sofa_cardio.alias("sofa_cardio"), sofa_renal.alias("sofa_renal"), sofa.alias("sofa"),
        qsofa.alias("qsofa"), news.alias("news2"),
        (pl.col("HR") / pl.col("SBP")).alias("shock_index"),
        (pl.col("SBP") - pl.col("DBP")).alias("pulse_pressure"),
        (pl.col("BUN") / pl.col("Creatinine")).alias("bun_cr"),
        sf.alias("spo2_fio2"),
    ]


def build_features(hourly: pl.DataFrame) -> pl.DataFrame:
    """hourly: raw rows sorted by (patient_id, t). Returns one feature row per input row."""
    df = hourly.sort([PID, T])
    keep = [c for c in df.columns if c not in DYNAMIC]
    df = df.select(keep + measurement_features() + delta_features())
    df = df.with_columns(score_features())
    df = df.with_columns(
        (pl.col("sofa") - pl.col("sofa").rolling_min(24, min_samples=1).over(PID)).alias("sofa_rise24"),
        (pl.col("news2") - pl.col("news2").rolling_min(24, min_samples=1).over(PID)).alias("news2_rise24"),
        pl.col("qsofa").rolling_max(6, min_samples=1).over(PID).alias("qsofa_max6"),
    )
    df = df.with_columns(trend_features())
    df = df.with_columns(
        pl.when(pl.col("Unit1") == 1).then(pl.lit(1)).when(pl.col("Unit2") == 1).then(pl.lit(2)).otherwise(pl.lit(0)).alias("unit"),
        pl.col("ICULOS").alias("iculos"),
    )
    float_cols = [c for c, d in df.schema.items() if d in (pl.Float64, pl.Int32, pl.Int64, pl.Int16, pl.Int8) and c not in (T,)]
    return df.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols if c not in ("SepsisLabel", "is_septic", "fold")])


# Columns that are not model inputs
NON_FEATURES = {
    PID, "site", T, "SepsisLabel", "is_septic", "t_sepsis", "t_last", "onset_left_censored",
    "train_mask", "hours_to_onset", "fold", "Unit1", "Unit2", "ICULOS",
}


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]


def process_columns(cols: list[str]) -> list[str]:
    """Measurement-process features: they describe *when/how often* things were measured."""
    return [c for c in cols if c.endswith(("__tsl", "__n", "__obs"))]


BASELINE_LR_FEATURES = (
    VITALS + LABS + ["Age", "Gender", "HospAdmTime", "iculos", "sofa", "qsofa", "news2", "shock_index",
                     "sofa_rise24", "news2_rise24"]
    + [f"{v}__slope12" for v in TREND_VARS] + [f"{v}__std12" for v in TREND_VARS]
)
