"""Leakage guards. These tests fail if any feature at time t uses information after t,
if a patient appears in more than one split, or if label-derived columns leak into X."""
import numpy as np
import polars as pl
import pytest

from sepsis_ews import features as F
from sepsis_ews import labels as L
from sepsis_ews.config import DT_LATE, LABEL, NONSEPTIC_TAIL_CENSOR_H, PID, T
from sepsis_ews.synthetic import make_cohort


@pytest.fixture(scope="module")
def cohort():
    return L.add_folds(L.add_onset(make_cohort(40, seed=1)))


def _frame_equal(a: pl.DataFrame, b: pl.DataFrame, cols) -> list[str]:
    bad = []
    for c in cols:
        x = a[c].cast(pl.Float64).to_numpy(); y = b[c].cast(pl.Float64).to_numpy()
        if not np.allclose(np.nan_to_num(x, nan=-7.7e9), np.nan_to_num(y, nan=-7.7e9), rtol=1e-5, atol=1e-5):
            bad.append(c)
    return bad


def check_causal(cohort: pl.DataFrame, builder, n_cuts: int = 4, seed: int = 0) -> list[str]:
    """Return feature columns whose value at t changes when rows after t are removed or altered."""
    rng = np.random.default_rng(seed)
    full = builder(cohort)
    cols = F.feature_columns(full)
    bad: set[str] = set()
    for pid in cohort[PID].unique().to_list()[:15]:
        pat = cohort.filter(pl.col(PID) == pid)
        n = pat.height
        for cut in rng.integers(1, max(n - 1, 2), n_cuts):
            # (1) truncation: drop the future entirely
            trunc = builder(pat.filter(pl.col(T) <= cut))
            ref = full.filter((pl.col(PID) == pid) & (pl.col(T) <= cut))
            bad |= set(_frame_equal(trunc, ref, cols))
            # (2) perturbation: scramble the future, past features must not move
            fut = pat.with_columns([
                pl.when(pl.col(T) > cut).then(pl.col(c) * 3.7 + 11).otherwise(pl.col(c)).alias(c)
                for c in ["HR", "Lactate", "SBP", "Resp", "Temp", "Platelets", "Creatinine", "O2Sat", "FiO2"]
            ])
            pert = builder(fut).filter(pl.col(T) <= cut)
            bad |= set(_frame_equal(pert, ref, cols))
    return sorted(bad)


def test_features_use_no_future_information(cohort):
    assert check_causal(cohort, F.build_features) == []


def test_leak_detector_has_teeth(cohort):
    """A deliberately leaky feature (backward fill) must be caught."""
    def leaky(df):
        out = F.build_features(df)
        return out.with_columns(pl.col("Lactate__obs").alias("x"),
                                df.sort([PID, T])["Lactate"].backward_fill().alias("lactate_bfill"))
    assert "lactate_bfill" in check_causal(cohort, leaky)


def test_no_label_derived_columns_in_features(cohort):
    cols = F.feature_columns(F.build_features(cohort))
    forbidden = {LABEL, "is_septic", "t_sepsis", "hours_to_onset", "train_mask", "t_last", "fold",
                 "onset_left_censored", PID, "site"}
    assert not forbidden & set(cols)
    # t_last (stay length) is future information in disguise
    assert not any(c.lower() in ("los", "los_h", "stay_length") or "t_last" in c for c in cols)


def test_patient_level_splits_are_disjoint_and_deterministic(cohort):
    per = cohort.group_by(PID).agg(pl.col("fold").n_unique().alias("k"))
    assert per["k"].max() == 1
    again = L.add_folds(L.add_onset(make_cohort(40, seed=1)))
    assert again.select(PID, "fold").unique().sort(PID).equals(cohort.select(PID, "fold").unique().sort(PID))


def test_onset_and_censoring_rules(cohort):
    sep = cohort.filter(pl.col("is_septic") == 1)
    first = sep.filter(pl.col(LABEL) == 1).group_by(PID).agg(pl.col(T).min().alias("f"))
    chk = sep.select(PID, "t_sepsis").unique().join(first, on=PID)
    assert (chk["t_sepsis"] == chk["f"] + 6).all()
    # no septic training row after onset + DT_LATE
    assert sep.filter(pl.col("train_mask") & (pl.col(T) > pl.col("t_sepsis") + DT_LATE)).height == 0
    # non-septic: last tail hours are censored out of training
    non = cohort.filter(pl.col("is_septic") == 0)
    assert non.filter(pl.col("train_mask") & (pl.col(T) > pl.col("t_last") - NONSEPTIC_TAIL_CENSOR_H)).height == 0
