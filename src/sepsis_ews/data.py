"""Data layer: raw PSV files -> one Parquet store, plus site-level profiling.

Each PhysioNet 2019 patient is one pipe-separated file with one row per ICU hour.
We add `patient_id`, `site` (A/B) and `t` (row index = hours since ICU admission).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from .config import DYNAMIC, LABEL, PID, PROCESSED, RAW, SITE, T, LABS, VITALS


def ingest(raw_dir: Path = RAW, out: Path = PROCESSED / "hourly.parquet") -> pl.DataFrame:
    frames = []
    for site in ("A", "B"):
        folder = raw_dir / f"training_set{site}"
        lf = pl.scan_csv(
            str(folder / "*.psv"),
            separator="|",
            null_values="NaN",
            include_file_paths="path",
            infer_schema_length=0,  # read as strings, cast explicitly below
        )
        frames.append(lf.with_columns(pl.lit(site).alias(SITE)))
    lf = pl.concat(frames, how="vertical")
    num_cols = [c for c in lf.collect_schema().names() if c not in ("path", SITE)]
    df = (
        lf.with_columns([pl.col(c).cast(pl.Float32) for c in num_cols])
        .with_columns(pl.col("path").str.extract(r"(p\d+)\.psv$").alias(PID))
        .drop("path")
        .collect()
    )
    # Row order inside each file is time order; scan preserves it. Build t per patient.
    df = df.with_columns(pl.int_range(pl.len()).over(PID).cast(pl.Int32).alias(T))
    df = df.with_columns(pl.col(LABEL).cast(pl.Int8)).sort([PID, T])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    return df


def load(path: Path = PROCESSED / "hourly.parquet") -> pl.DataFrame:
    return pl.read_parquet(path)


def cohort_summary(df: pl.DataFrame) -> pl.DataFrame:
    pat = df.group_by([SITE, PID]).agg(
        pl.len().alias("los_h"),
        pl.col(LABEL).max().alias("septic"),
        pl.col("Age").first(),
        pl.col("Gender").first(),
        pl.col("Unit1").first(),
        pl.col("Unit2").first(),
    )
    return (
        pat.group_by(SITE)
        .agg(
            pl.len().alias("patients"),
            pl.col("los_h").sum().alias("patient_hours"),
            pl.col("septic").mean().mul(100).round(2).alias("septic_pct"),
            pl.col("los_h").median().alias("median_los_h"),
            pl.col("Age").median().alias("median_age"),
            pl.col("Gender").mean().mul(100).round(1).alias("male_pct"),
            (pl.col("Unit1").is_null() & pl.col("Unit2").is_null()).mean().mul(100).round(1).alias("unit_missing_pct"),
        )
        .sort(SITE)
    )


def missingness_profile(df: pl.DataFrame) -> pl.DataFrame:
    """% of patient-hours with a measurement, and measurements per patient-day, by site."""
    con = duckdb.connect()
    con.register("h", df.select([SITE, PID] + DYNAMIC).to_arrow())
    parts = []
    for v in DYNAMIC:
        parts.append(
            f"""SELECT site, '{v}' AS variable,
                       100*AVG(CASE WHEN "{v}" IS NULL THEN 0 ELSE 1 END) AS pct_hours_observed,
                       24.0*SUM(CASE WHEN "{v}" IS NULL THEN 0 ELSE 1 END)/COUNT(*) AS per_patient_day,
                       100*AVG(CASE WHEN n_obs>0 THEN 1 ELSE 0 END) AS pct_patients_ever
                FROM (SELECT site, patient_id, "{v}",
                             SUM(CASE WHEN "{v}" IS NULL THEN 0 ELSE 1 END) OVER (PARTITION BY patient_id) AS n_obs
                      FROM h) GROUP BY site"""
        )
    out = pl.from_pandas(con.sql(" UNION ALL ".join(parts)).df())  # .df() exists in every duckdb release
    wide = out.pivot(index="variable", on="site", values=["pct_hours_observed", "per_patient_day", "pct_patients_ever"])
    wide = wide.with_columns(
        pl.when(pl.col("variable").is_in(VITALS)).then(pl.lit("vital")).otherwise(pl.lit("lab")).alias("group"),
        (pl.col("per_patient_day_B") / pl.col("per_patient_day_A")).alias("sampling_ratio_B_over_A"),
    )
    return wide.sort("sampling_ratio_B_over_A")


def sampling_interval_profile(df: pl.DataFrame) -> pl.DataFrame:
    """Median hours between consecutive measurements of each lab, by site."""
    rows = []
    for v in LABS + VITALS:
        sub = df.filter(pl.col(v).is_not_null()).select([SITE, PID, T])
        gaps = sub.with_columns(pl.col(T).diff().over(PID).alias("gap")).drop_nulls("gap")
        for site in ("A", "B"):
            g = gaps.filter(pl.col(SITE) == site)["gap"].to_numpy()
            rows.append({"variable": v, "site": site,
                         "median_gap_h": float(np.median(g)) if len(g) else np.nan,
                         "p90_gap_h": float(np.percentile(g, 90)) if len(g) else np.nan})
    return pl.DataFrame(rows).pivot(index="variable", on="site", values=["median_gap_h", "p90_gap_h"])
