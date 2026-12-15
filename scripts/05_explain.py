"""Step 5 - explainability (SHAP), subgroup performance, and failure analysis of the 50 worst false negatives.

Primary model for this step: LightGBM trained at hospital A, examined internally (A test)
and after transfer (B test), plus the reverse direction for the subgroup table.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import shap  # noqa: E402

from sepsis_ews import features as F  # noqa: E402
from sepsis_ews import metrics as M  # noqa: E402
from sepsis_ews.config import FIGURES, LABEL, MODELS, PID, PROCESSED, TABLES, TEST_FOLD  # noqa: E402
from sepsis_ews.plotting import SERIES, SITE_COLOR, TEXT2, save, style  # noqa: E402

style()
R = pl.read_csv(TABLES / "results_all.csv")
P = pl.read_parquet(PROCESSED / "preds_eval.parquet").filter(pl.col("fold") == TEST_FOLD)
booster = {s: lgb.Booster(model_file=str(MODELS / f"lgbm_at_{s}.txt")) for s in ("A", "B")}
COLS = booster["A"].feature_name()
feat = pl.scan_parquet(PROCESSED / "features.parquet").filter(pl.col("fold") == TEST_FOLD).collect()


def thr_of(exp):
    return float(R.filter(pl.col("experiment") == exp)["threshold"][0])


# ============================================================================= SHAP
rng = np.random.default_rng(0)
shap_out = {}
for s, ev in (("A", "A"), ("A", "B")):
    sub = feat.filter(pl.col("site") == ev)
    pos = np.flatnonzero(sub[LABEL].to_numpy() == 1); neg = np.flatnonzero(sub[LABEL].to_numpy() == 0)
    idx = np.r_[rng.choice(pos, min(3000, len(pos)), replace=False), rng.choice(neg, 9000, replace=False)]
    X = sub[idx].select(COLS).to_numpy().astype(np.float32)
    sv = shap.TreeExplainer(booster[s]).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    shap_out[(s, ev)] = (sv, X)

sv, X = shap_out[("A", "A")]
order = np.argsort(-np.abs(sv).mean(0))[:20]
fig, ax = plt.subplots(figsize=(8, 7))
for r_, j in enumerate(order[::-1]):
    v = X[:, j]; ok = np.isfinite(v)
    lo, hi = np.nanpercentile(v, [5, 95]) if ok.any() else (0, 1)
    c = np.clip((np.nan_to_num(v, nan=lo) - lo) / (hi - lo + 1e-9), 0, 1)
    jitter = rng.normal(0, 0.12, len(v))
    ax.scatter(sv[:, j], r_ + jitter, c=c, cmap="coolwarm", s=3, alpha=0.5, rasterized=True)
ax.set_yticks(range(20)); ax.set_yticklabels([COLS[j] for j in order[::-1]], fontsize=8)
ax.axvline(0, color="#999999", lw=1)
ax.set_xlabel("SHAP value (log-odds contribution)   colour: feature value low (blue) -> high (red)")
ax.set_title("What drives the hospital-A model (SHAP, 12k hours)")
save(fig, FIGURES / "05_shap_beeswarm_A.png")

# importance in A vs after transfer to B
imp_A = np.abs(shap_out[("A", "A")][0]).mean(0); imp_B = np.abs(shap_out[("A", "B")][0]).mean(0)
top = np.argsort(-(imp_A + imp_B))[:20]
fig, ax = plt.subplots(figsize=(8, 6.5))
yy = np.arange(len(top))[::-1]
ax.barh(yy + 0.2, imp_A[top], 0.38, color=SITE_COLOR["A"], label="on hospital A (internal)")
ax.barh(yy - 0.2, imp_B[top], 0.38, color=SITE_COLOR["B"], label="on hospital B (after transfer)")
ax.set_yticks(yy); ax.set_yticklabels([COLS[j] for j in top], fontsize=8)
ax.set_xlabel("mean |SHAP|"); ax.set_title("Same model, different reasons: feature reliance shifts at the new site")
ax.legend(fontsize=8)
save(fig, FIGURES / "05_shap_shift_A_to_B.png")
proc = set(F.process_columns(COLS))
pi = np.array([c in proc for c in COLS])
shap_summary = {
    "top20_A_internal": [[COLS[j], float(imp_A[j])] for j in np.argsort(-imp_A)[:20]],
    "process_feature_share_of_total_|SHAP|_A_internal": float(imp_A[pi].sum() / imp_A.sum()),
    "process_feature_share_of_total_|SHAP|_A_on_B": float(imp_B[pi].sum() / imp_B.sum()),
}
json.dump(shap_summary, open(TABLES / "shap_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in shap_summary.items() if "share" in k}, indent=1))

# ============================================================================= subgroups
def age_band(a):
    return pl.when(a < 45).then(pl.lit("18-44")).when(a < 65).then(pl.lit("45-64")).when(a < 80).then(pl.lit("65-79")).otherwise(pl.lit("80+"))


P = P.with_columns(age_band(pl.col("Age")).alias("age_band"),
                   pl.when(pl.col("Gender") == 1).then(pl.lit("male")).otherwise(pl.lit("female")).alias("sex"),
                   pl.col("unit").cast(pl.Int8).replace_strict({0: "unknown", 1: "MICU", 2: "SICU"}, default="unknown").alias("icu_unit"))
rows = []
for exp, ev, setting in (("lgbm@A", "A", "internal"), ("lgbm@A", "B", "external"), ("lgbm@B", "B", "internal"), ("lgbm@B", "A", "external")):
    thr = thr_of(exp)
    d = P.filter(pl.col("site") == ev)
    for grp in ("age_band", "sex", "icu_unit"):
        for g in sorted(d[grp].unique().to_list()):
            q = d.filter(pl.col(grp) == g)
            sc = q[exp].to_numpy(); yy_ = q[LABEL].to_numpy()
            tab = M.utility_table(q["t"].to_numpy(), q["t_sepsis"].to_numpy().astype(float), q["is_septic"].to_numpy())
            st = M.alert_stats(q[PID].to_numpy(), q["t"].to_numpy(), sc >= thr, q["is_septic"].to_numpy(), q["t_sepsis"].to_numpy().astype(float))
            n_sep = q.filter(pl.col("is_septic") == 1)[PID].n_unique()
            rows.append(dict(model=exp, eval_site=ev, setting=setting, attribute=grp, group=g, patients=q[PID].n_unique(),
                             septic_patients=n_sep, auroc=M.auroc(yy_, sc), auprc=M.auprc(yy_, sc),
                             utility=M.normalized_utility(tab, sc >= thr) if n_sep else np.nan,
                             patient_sensitivity=st["patient_sensitivity_by_onset"], nonseptic_alerted=st["nonseptic_patients_alerted"],
                             alerts_per_patient_day=st["alerts_per_patient_day"]))
S = pl.DataFrame(rows)
S.write_csv(TABLES / "subgroups.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, grp, lab in zip(axes, ("age_band", "sex", "icu_unit"), ("Age band", "Sex", "ICU unit")):
    for k, (exp, ev, c, nm) in enumerate((("lgbm@A", "A", SITE_COLOR["A"], "A model on A"), ("lgbm@A", "B", SITE_COLOR["B"], "A model on B"))):
        q = S.filter((pl.col("model") == exp) & (pl.col("eval_site") == ev) & (pl.col("attribute") == grp))
        xs = np.arange(q.height)
        ax.bar(xs + (-0.2 if k == 0 else 0.2), q["auroc"], 0.38, color=c, label=nm)
        for x_, v, n in zip(xs, q["auroc"], q["septic_patients"]):
            ax.text(x_ + (-0.2 if k == 0 else 0.2), v + 0.005, f"{v:.2f}\nn={n}", ha="center", fontsize=6.5, color=TEXT2)
        ax.set_xticks(xs); ax.set_xticklabels(q["group"])
    ax.set_ylim(0.5, 0.95); ax.set_title(lab)
axes[0].set_ylabel("AUROC (hourly)"); axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Subgroup discrimination, internal vs transferred (n = septic patients in group)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, FIGURES / "05_subgroups.png")

# ============================================================================= 50 worst false negatives (A model on B)
exp, ev = "lgbm@A", "B"
thr = thr_of(exp)
d = P.filter((pl.col("site") == ev) & (pl.col("is_septic") == 1))
pre = d.filter(pl.col("t") <= pl.col("t_sepsis"))
fb = feat.filter((pl.col("site") == ev) & (pl.col("is_septic") == 1) & (pl.col("t") <= pl.col("t_sepsis")))
lab_n = [f"{c}__n" for c in F.LABS]
per = (
    pre.group_by(PID).agg(pl.col(exp).max().alias("max_risk_pre_onset"), pl.len().alias("hours_before_onset"),
                          pl.col("onset_left_censored").first(), pl.col("Age").first(), pl.col("icu_unit").first(),
                          pl.col("t_sepsis").first())
    .join(fb.group_by(PID).agg(pl.sum_horizontal([pl.col(c).last() for c in lab_n]).alias("labs_measured_by_onset"),
                               pl.col("news2").max().alias("max_news2"), pl.col("qsofa").max().alias("max_qsofa"),
                               pl.col("sofa").max().alias("max_sofa"), pl.col("HR__n").last().alias("hr_measurements"),
                               pl.col("Lactate__n").last().alias("lactate_measurements"),
                               pl.col("Temp__n").last().alias("temp_measurements")), on=PID, how="left")
    .with_columns((pl.col("max_risk_pre_onset") >= thr).alias("detected"))
)
missed = per.filter(~pl.col("detected")).sort("max_risk_pre_onset").head(50)
missed.write_csv(TABLES / "worst50_false_negatives_A_to_B.csv")


def cat(r):
    if r["hours_before_onset"] <= 7:
        return "onset within ~6 h of ICU admission (little or no lead-time window)"
    if (r["labs_measured_by_onset"] or 0) <= 3:
        return "almost no labs before onset"
    if (r["max_news2"] or 0) <= 4 and (r["max_sofa"] or 0) <= 2:
        return "physiologically quiet before onset (low NEWS2 and SOFA)"
    return "abnormal physiology the model did not weight"


missed = missed.with_columns(pl.Series("category", [cat(r) for r in missed.iter_rows(named=True)]))
missed.write_csv(TABLES / "worst50_false_negatives_A_to_B.csv")
cmp = pl.concat([
    per.filter(pl.col("detected")).select(pl.lit("detected septic").alias("group"), pl.exclude(PID, "icu_unit", "detected")),
    missed.select(pl.lit("50 worst missed").alias("group"), pl.exclude(PID, "icu_unit", "detected", "category")),
], how="diagonal").group_by("group").agg(
    pl.len().alias("patients"), pl.col("hours_before_onset").median(), pl.col("labs_measured_by_onset").median(),
    pl.col("max_news2").median(), pl.col("max_sofa").median(), pl.col("onset_left_censored").mean().alias("onset_at_admission_share"),
    pl.col("Age").median(),
)
cmp.write_csv(TABLES / "worst50_vs_detected.csv")
summary = missed.group_by("category").len().sort("len", descending=True)
summary.write_csv(TABLES / "worst50_categories.csv")
print(cmp); print(summary)

# Example patient timeline (detected early, transferred model) -> figure + JSON for the demo
cand = per.filter(pl.col("detected") & (pl.col("hours_before_onset") > 20)).sort("t_sepsis")
ex_pid = cand[PID][len(cand) // 2]
q = P.filter(pl.col(PID) == ex_pid).sort("t")
fq = feat.filter(pl.col(PID) == ex_pid).sort("t")
sv = shap.TreeExplainer(booster["A"]).shap_values(fq.select(COLS).to_numpy().astype(np.float32))
sv = sv[1] if isinstance(sv, list) else sv
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
tt = q["t"].to_numpy(); ts0 = float(q["t_sepsis"][0])
axes[0].plot(tt, q[exp], color=SITE_COLOR["A"], label="risk (A model)"); axes[0].axhline(thr, color="#999999", ls="--", lw=1, label="alert threshold")
axes[0].axvline(ts0, color=SERIES[7], lw=1.2, label="sepsis onset"); axes[0].legend(fontsize=8); axes[0].set_ylabel("risk")
axes[0].set_title(f"Patient {ex_pid} (hospital B) scored by the hospital-A model")
for c, col in (("HR", SERIES[7]), ("Resp", SERIES[2]), ("MAP", SERIES[6])):
    axes[1].plot(tt, fq[c], label=c, color=col, lw=1.4)
axes[1].legend(fontsize=8, ncol=3); axes[1].set_ylabel("vitals (LOCF)")
first_alert = int(np.argmax(q[exp].to_numpy() >= thr))
top = np.argsort(-np.abs(sv[first_alert]))[:6]
for k, j in enumerate(top):
    axes[2].plot(tt, sv[:, j], lw=1.3, color=SERIES[k], label=COLS[j])
axes[2].axvline(tt[first_alert], color="#999999", lw=1, ls=":"); axes[2].axhline(0, color="#cccccc", lw=1)
axes[2].legend(fontsize=7, ncol=3); axes[2].set_ylabel("SHAP"); axes[2].set_xlabel("ICU hour")
fig.tight_layout()
save(fig, FIGURES / "05_patient_timeline_example.png")
print("example patient", ex_pid, "first alert at", tt[first_alert], "onset", ts0)
