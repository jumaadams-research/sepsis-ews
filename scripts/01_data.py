"""Step 1 - data layer: ingest PSV -> Parquet, profile cohorts, missingness and sampling by site,
then build the causal feature table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from sepsis_ews import data, features, labels  # noqa: E402
from sepsis_ews.config import FIGURES, PROCESSED, TABLES  # noqa: E402
from sepsis_ews.plotting import SITE_COLOR, save, style  # noqa: E402

FIGURES.mkdir(parents=True, exist_ok=True); TABLES.mkdir(parents=True, exist_ok=True)
style()

hourly = data.ingest() if not (PROCESSED / "hourly.parquet").exists() else data.load()
data.cohort_summary(hourly).write_csv(TABLES / "cohort_summary.csv")
miss = data.missingness_profile(hourly)
miss.write_csv(TABLES / "missingness_by_site.csv")
gaps = data.sampling_interval_profile(hourly)
gaps.write_csv(TABLES / "sampling_interval_by_site.csv")
print(data.cohort_summary(hourly))

# Figure: % of patient-hours observed, A vs B, every variable
m = miss.sort("pct_hours_observed_A", descending=True)
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(m.height); w = 0.4
ax.bar(x - w / 2 - 0.01, m["pct_hours_observed_A"], w, color=SITE_COLOR["A"], label="Hospital A")
ax.bar(x + w / 2 + 0.01, m["pct_hours_observed_B"], w, color=SITE_COLOR["B"], label="Hospital B")
ax.set_yscale("log"); ax.set_ylabel("% of patient-hours with a value (log)")
ax.set_xticks(x); ax.set_xticklabels(m["variable"], rotation=75, fontsize=8)
ax.set_title("Missingness differs by hospital: same variables, different measurement habits")
ax.legend(loc="upper right")
save(fig, FIGURES / "01_missingness_by_site.png")

# Figure: sampling-rate ratio B/A for labs (log2)
lab = miss.filter((pl.col("group") == "lab") | pl.col("variable").is_in(["EtCO2", "DBP"])).drop_nulls("sampling_ratio_B_over_A")
lab = lab.with_columns(pl.col("sampling_ratio_B_over_A").clip(upper_bound=64)).sort("sampling_ratio_B_over_A")
fig, ax = plt.subplots(figsize=(7, 6.5))
r = np.log2(lab["sampling_ratio_B_over_A"].to_numpy())
ax.barh(lab["variable"], r, color=[SITE_COLOR["B"] if v > 0 else SITE_COLOR["A"] for v in r], height=0.7)
ax.axvline(0, color="#999999", lw=1)
ax.set_xlabel("log2(measurements per patient-day, B / A)   <- A samples more | B samples more ->")
ax.set_title("Measurement frequency is itself a site signature")
for i, v in enumerate(r):
    ax.text(v + (0.05 if v >= 0 else -0.05), i, ("B only" if v >= 6 else f"{2**v:.2f}x"), va="center", ha="left" if v >= 0 else "right", fontsize=7, color="#666666")
save(fig, FIGURES / "01_lab_sampling_ratio.png")

# Labels, folds, features
df = labels.add_folds(labels.add_onset(hourly))
feat = features.build_features(df)
feat.write_parquet(PROCESSED / "features.parquet", compression="zstd")
print("features:", feat.shape)
