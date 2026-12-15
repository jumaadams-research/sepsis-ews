"""Onset definition, censoring and leakage-safe patient-level splits.

Challenge convention: SepsisLabel = 1 from (t_sepsis - 6) onward, so
    t_sepsis = first labelled hour + 6.
If the first labelled hour is 0, onset happened within the first 6 ICU hours
(or before admission) and is left-censored; we flag those patients.

Training rows (`train_mask`):
  * septic stays: hours t <= t_sepsis + DT_LATE (after that the utility is 0 and
    the task becomes detection, not early warning);
  * non-septic stays: drop the last NONSEPTIC_TAIL_CENSOR_H hours, whose
    "no sepsis in the next 6 h" label is unobserved after ICU discharge.
Evaluation always uses every row, exactly as the official scorer does.
"""
from __future__ import annotations

import hashlib

import polars as pl

from .config import DT_LATE, DT_OPTIMAL, LABEL, N_FOLDS, NONSEPTIC_TAIL_CENSOR_H, PID, T


def add_onset(df: pl.DataFrame, tail_censor_h: int = NONSEPTIC_TAIL_CENSOR_H) -> pl.DataFrame:
    first_pos = (
        pl.when(pl.col(LABEL) == 1).then(pl.col(T)).otherwise(None).min().over(PID)
    )
    df = df.with_columns(
        pl.col(LABEL).max().over(PID).cast(pl.Int8).alias("is_septic"),
        (first_pos - DT_OPTIMAL).alias("t_sepsis"),  # first label + 6
        pl.col(T).max().over(PID).alias("t_last"),
    )
    df = df.with_columns(
        ((pl.col("is_septic") == 1) & (pl.col("t_sepsis") - (-DT_OPTIMAL) == 0)).alias("onset_left_censored"),
        pl.when(pl.col("is_septic") == 1)
        .then(pl.col(T) <= pl.col("t_sepsis") + DT_LATE)
        .otherwise(pl.col(T) <= pl.col("t_last") - tail_censor_h)
        .alias("train_mask"),
        (pl.col(T) - pl.col("t_sepsis")).alias("hours_to_onset"),
    )
    return df


def fold_of(pid: str, n_folds: int = N_FOLDS) -> int:
    """Deterministic patient-level fold from a hash of the id (stable across runs/machines)."""
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % n_folds


def add_folds(df: pl.DataFrame, n_folds: int = N_FOLDS) -> pl.DataFrame:
    pids = df.select(PID).unique()
    pids = pids.with_columns(
        pl.col(PID).map_elements(lambda p: fold_of(p, n_folds), return_dtype=pl.Int8).alias("fold")
    )
    return df.join(pids, on=PID, how="left")
