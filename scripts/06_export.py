"""Step 6 - export the deployment config (frozen threshold + metrics) and demo data for the static site.

Demo data: a small, stratified set of test-fold patients (PhysioNet 2019 data are CC BY 4.0),
with hourly vitals, risk from the deployed model and from the transferred single-site model,
and the top LightGBM TreeSHAP contributions at the first alert and at the last hour.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb
import numpy as np
import polars as pl

from sepsis_ews import __version__
from sepsis_ews.config import LABEL, MODELS, PID, PROCESSED, ROOT, TABLES, TEST_FOLD

DEPLOY_EXP = os.environ.get("DEPLOY_EXP", "lgbm@AB")
R = pl.read_csv(TABLES / "results_all.csv")


def res(exp, site):
    r = R.filter((pl.col("experiment") == exp) & (pl.col("eval_site") == site))
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.row(0, named=True).items()} if r.height else None


thr = float(R.filter(pl.col("experiment") == DEPLOY_EXP)["threshold"][0])
model_file = f"models/{DEPLOY_EXP.replace('@', '_at_')}.txt"
deploy = {
    "version": __version__, "experiment": DEPLOY_EXP, "model_file": model_file, "threshold": thr,
    "threshold_rule": "maximises the PhysioNet 2019 normalised utility on pooled A+B validation folds; frozen before test",
    "training_data": "PhysioNet/CinC 2019 training sets A and B, patient-level folds 0-2",
    "intended_use": "Research and education. Not a medical device. Not validated for clinical use.",
    "test_metrics": {s: res(DEPLOY_EXP, s) for s in ("A", "B")},
}
(MODELS / "deploy.json").write_text(json.dumps(deploy, indent=1, default=float))
print("deploy:", DEPLOY_EXP, "threshold", thr)

# ----------------------------------------------------------------------------- demo patients
P = pl.read_parquet(PROCESSED / "preds_eval.parquet").filter(pl.col("fold") == TEST_FOLD)
feat = pl.scan_parquet(PROCESSED / "features.parquet").filter(pl.col("fold") == TEST_FOLD).collect()
b_dep = lgb.Booster(model_file=str(ROOT / model_file))
FEATS = b_dep.feature_name()
thr_A = float(R.filter(pl.col("experiment") == "lgbm@A")["threshold"][0])
thr_B = float(R.filter(pl.col("experiment") == "lgbm@B")["threshold"][0])

per = P.group_by(PID).agg(
    pl.col("site").first(), pl.col("is_septic").first(), pl.col("t_sepsis").first(), pl.len().alias("n"),
    (pl.col(DEPLOY_EXP).filter(pl.col("t") <= pl.col("t_sepsis").fill_null(10_000)) >= thr).any().alias("hit"),
    (pl.col(DEPLOY_EXP) >= thr).any().alias("any_alert"),
).filter((pl.col("n") >= 18) & (pl.col("n") <= 120))
rng = np.random.default_rng(11)
picks = []
for s in ("A", "B"):
    q = per.filter(pl.col("site") == s)
    for cond, k in ((pl.col("is_septic").eq(1) & pl.col("hit") & (pl.col("t_sepsis") > 14), 4),
                    (pl.col("is_septic").eq(1) & ~pl.col("hit"), 2),
                    (pl.col("is_septic").eq(0) & pl.col("any_alert"), 2),
                    (pl.col("is_septic").eq(0) & ~pl.col("any_alert"), 3)):
        ids = q.filter(cond)[PID].to_list()
        picks += list(rng.choice(ids, min(k, len(ids)), replace=False))

VIT = ["HR", "MAP", "SBP", "Resp", "Temp", "O2Sat", "Lactate", "WBC", "Creatinine", "Platelets"]
patients = []
for p in picks:
    q = P.filter(pl.col(PID) == p).sort("t")
    f = feat.filter(pl.col(PID) == p).sort("t")
    X = f.select(FEATS).to_numpy().astype(np.float32); X[~np.isfinite(X)] = np.nan
    contrib = b_dep.predict(X, pred_contrib=True)[:, :-1]
    risk = q[DEPLOY_EXP].to_numpy()
    s = q["site"][0]; other = "B" if s == "A" else "A"
    transfer = q[f"lgbm@{other}"].to_numpy(); thr_t = thr_B if other == "B" else thr_A
    alerts = np.flatnonzero(risk >= thr)
    fa = int(alerts[0]) if len(alerts) else None

    def top(i, k=6):
        j = np.argsort(-np.abs(contrib[i]))[:k]
        return [{"feature": FEATS[m], "value": None if np.isnan(X[i, m]) else round(float(X[i, m]), 3),
                 "contribution": round(float(contrib[i, m]), 4)} for m in j]

    ts = q["t_sepsis"][0]
    patients.append({
        "id": p, "site": s, "septic": bool(q["is_septic"][0]), "onset_hour": None if ts is None or np.isnan(ts) else int(ts),
        "age": float(q["Age"][0]) if q["Age"][0] is not None else None, "sex": "male" if q["Gender"][0] == 1 else "female",
        "unit": {0: "unknown", 1: "MICU", 2: "SICU"}.get(int(q["unit"][0]), "unknown"),
        "hours": q["t"].to_list(), "risk": [round(float(v), 4) for v in risk],
        "transfer_model": f"lgbm@{other}", "transfer_risk": [round(float(v), 4) for v in transfer], "transfer_threshold": thr_t,
        "vitals": {v: [None if (x is None or np.isnan(x)) else round(float(x), 2) for x in f[v].to_list()] for v in VIT},
        "label": q[LABEL].to_list(), "first_alert_hour": fa,
        "explain": {"first_alert": top(fa) if fa is not None else None, "last_hour": top(len(risk) - 1)},
    })

key = ["experiment", "eval_site", "setting", "auroc", "auroc_lo", "auroc_hi", "auprc", "utility", "utility_lo", "utility_hi",
       "utility_oracle_thr", "patient_sensitivity", "median_lead_h", "alerts_per_patient_day", "nonseptic_alerted", "ece", "cal_slope"]
summary = R.select([c for c in key if c in R.columns]).to_dicts()
site_dir = ROOT / "site" / "data"; site_dir.mkdir(parents=True, exist_ok=True)
(site_dir / "demo.json").write_text(json.dumps({"threshold": thr, "deploy": DEPLOY_EXP, "patients": patients,
                                                 "results": summary}, default=float, separators=(",", ":")))
print("demo patients:", len(patients), "->", site_dir / "demo.json")
