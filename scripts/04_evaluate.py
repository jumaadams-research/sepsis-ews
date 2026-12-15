"""Step 4 - clinical evaluation of every cached prediction column.

For every experiment the alert threshold is chosen to maximise the challenge
utility on the *source* hospital's validation fold, then frozen and applied to
the test fold (internal) and to the other hospital's test fold (external). The
"oracle" utility (threshold tuned on the evaluation set itself) is reported only
to show how much is lost to threshold shift.

Outputs: reports/tables/*.csv|json and reports/figures/04_*.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from sepsis_ews import metrics as M  # noqa: E402
from sepsis_ews.config import FIGURES, LABEL, MODELS, PID, PROCESSED, TABLES, TEST_FOLD, VAL_FOLD  # noqa: E402
from sepsis_ews.plotting import SERIES, SITE_COLOR, TEXT2, save, style  # noqa: E402

style()
N_BOOT = 200
FIG_ONLY = "--figures-only" in sys.argv
P = pl.read_parquet(PROCESSED / "preds.parquet")
if (PROCESSED / "preds_grud.parquet").exists():
    P = P.join(pl.read_parquet(PROCESSED / "preds_grud.parquet"), on=[PID, "t"], how="left")
EXPS = [c for c in P.columns if "@" in c]

site = P["site"].to_numpy(); fold = P["fold"].to_numpy(); pid = P[PID].to_numpy(); t = P["t"].to_numpy()
y = P[LABEL].to_numpy(); sep = P["is_septic"].to_numpy(); ts = P["t_sepsis"].to_numpy().astype(float)
TAB = M.utility_table(t, ts, sep)


def mask(sites, f):
    return np.isin(site, list(sites)) & (fold == f)


# ----------------------------------------------------------------------------- recalibration on target slices
feat_cache = {}


def slice_preds(src, tg, tag):
    """Base LightGBM (trained on src) scored on the labelled target slice (never seen in training)."""
    if (tg, tag) not in feat_cache:
        sl = json.load(open(PROCESSED / f"slice_{tg}_{tag}.json"))
        fe = pl.scan_parquet(PROCESSED / "features.parquet").filter(pl.col(PID).is_in(sl)).collect()
        feat_cache[(tg, tag)] = fe
    fe = feat_cache[(tg, tag)]
    b = lgb.Booster(model_file=str(MODELS / f"lgbm_at_{src}.txt"))
    X = fe.select(b.feature_name()).to_numpy().astype(np.float32)
    return fe, b.predict(X)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


recal_thr = {}
for src, tg in ((() if "--figures-only" in sys.argv else (("A", "B"), ("B", "A")))):
    for tag in ("2pct", "5pct", "10pct", "25pct"):
        if not (PROCESSED / f"slice_{tg}_{tag}.json").exists():
            continue
        fe, ps = slice_preds(src, tg, tag)
        ys = fe[LABEL].to_numpy()
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(logit(ps).reshape(-1, 1), ys)
        name = f"recal_{tag}@{src}>{tg}"
        P = P.with_columns(pl.Series(name, lr.predict_proba(logit(P[f"lgbm@{src}"].to_numpy()).reshape(-1, 1))[:, 1]))
        # threshold re-selected on the slice (utility-optimal), in recalibrated probability space
        tab_s = M.utility_table(fe["t"].to_numpy(), fe["t_sepsis"].to_numpy().astype(float), fe["is_septic"].to_numpy())
        thr, _ = M.best_threshold(tab_s, lr.predict_proba(logit(ps).reshape(-1, 1))[:, 1])
        recal_thr[name] = thr
        EXPS.append(name)


# ----------------------------------------------------------------------------- per-experiment evaluation
def parse(name):
    model, rest = name.split("@")
    if ">" in rest:
        s, tg = rest.split(">"); return model, s, [tg]
    if rest == "AB":
        return model, "AB", ["A", "B"]
    return model, rest, [rest, "B" if rest == "A" else "A"]


if FIG_ONLY:
    P = pl.read_parquet(PROCESSED / "preds_eval.parquet")
    EXPS = []
rows = []
boot_models = {"lgbm", "grud", "logreg", "news2", "qsofa", "sofa_rise24", "lgbm_noproc", "lgbm_sitenorm",
               "lgbm_sitenorm_noproc", "lgbm_iw", "lgbm_AB"}
for name in EXPS:
    model, s, targets = parse(name)
    score = P[name].to_numpy()
    if np.isnan(score).all():
        continue
    vmask = mask(s if s != "AB" else "AB", VAL_FOLD) & ~np.isnan(score)
    if name in recal_thr:
        thr = recal_thr[name]
    else:
        sub = np.flatnonzero(vmask)
        tab_v = M.UtilityTable(TAB.u_pos[sub], TAB.u_neg[sub], TAB.u_best[sub], TAB.u_best[sub].sum(), TAB.u_neg[sub].sum())
        thr, _ = M.best_threshold(tab_v, score[sub])
    for tg in targets:
        m = mask(tg, TEST_FOLD); idx = np.flatnonzero(m)
        sc = score[idx]; yy = y[idx]
        pred_all = score >= thr
        tab_t = M.UtilityTable(TAB.u_pos[idx], TAB.u_neg[idx], TAB.u_best[idx], TAB.u_best[idx].sum(), TAB.u_neg[idx].sum())
        util = M.normalized_utility(tab_t, sc >= thr)
        _, util_oracle = M.best_threshold(tab_t, sc)
        setting = "internal" if (tg == s or s == "AB") else ("adapted" if ">" in name else "external")
        if ">" in name and (name.startswith("ft_") or name.startswith("recal_")):
            setting = "finetuned" if name.startswith("ft_") else "recalibrated"
        st = M.alert_stats(pid[idx], t[idx], sc >= thr, sep[idx], ts[idx])
        slope, intercept = M.calibration_slope_intercept(yy, sc) if model not in ("qsofa",) else (np.nan, np.nan)
        thr80 = M.threshold_for_patient_sensitivity(pid[idx], t[idx], sc, sep[idx], ts[idx], 0.8)
        st80 = M.alert_stats(pid[idx], t[idx], sc >= thr80, sep[idx], ts[idx])
        r = dict(experiment=name, model=model, train_site=s, eval_site=tg, setting=setting,
                 auroc=M.auroc(yy, sc), auprc=M.auprc(yy, sc), prevalence=float(yy.mean()),
                 utility=util, utility_oracle_thr=util_oracle, threshold=thr,
                 brier=M.brier(yy, sc), ece=M.ece(yy, sc), cal_slope=slope, cal_intercept=intercept,
                 alerts_per_patient_day=st["alerts_per_patient_day"],
                 patient_sensitivity=st["patient_sensitivity_by_onset"], median_lead_h=st["median_lead_h"],
                 nonseptic_alerted=st["nonseptic_patients_alerted"], patient_ppv=st["ppv_patient"],
                 sens80_alerts_per_patient_day=st80["alerts_per_patient_day"], sens80_median_lead_h=st80["median_lead_h"],
                 sens80_nonseptic_alerted=st80["nonseptic_patients_alerted"])
        if model in boot_models and ">" not in name or name.startswith(("lgbm_iw", "lgbm_sitenorm")):
            r["auroc_lo"], r["auroc_hi"] = M.patient_bootstrap(pid[idx], lambda j: M.auroc(yy[j], sc[j]), N_BOOT)
            r["auprc_lo"], r["auprc_hi"] = M.patient_bootstrap(pid[idx], lambda j: M.auprc(yy[j], sc[j]), N_BOOT)
            pr = sc >= thr
            r["utility_lo"], r["utility_hi"] = M.patient_bootstrap(pid[idx], lambda j: M.subset_utility(tab_t, pr, j), N_BOOT)
        rows.append(r)
        print(f"{name:32s} -> {tg} [{setting:12s}] AUROC {r['auroc']:.3f} AUPRC {r['auprc']:.3f} "
              f"U {util:.3f} (oracle {util_oracle:.3f}) sens {r['patient_sensitivity']:.2f} "
              f"alerts/pd {r['alerts_per_patient_day']:.2f}", flush=True)

if FIG_ONLY:
    R = pl.read_csv(TABLES / "results_all.csv")
else:
    R = pl.DataFrame(rows)
    R.write_csv(TABLES / "results_all.csv")
    P.write_parquet(PROCESSED / "preds_eval.parquet")


# ----------------------------------------------------------------------------- figures
def get(exp, tg, col="utility"):
    v = R.filter((pl.col("experiment") == exp) & (pl.col("eval_site") == tg))
    return float(v[col][0]) if v.height else np.nan


# Fig 1: internal vs external for each model family, both directions
fams = [("qsofa", "qSOFA"), ("news2", "NEWS2-style"), ("sofa_rise24", "SOFA rise (24 h)"), ("logreg", "Logistic regression"),
        ("lgbm", "LightGBM"), ("grud", "GRU-D")]
fams = [f for f in fams if f"{f[0]}@A" in R["experiment"].to_list()]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, metric, lab in zip(axes, ("auroc", "auprc", "utility"), ("AUROC (hourly)", "AUPRC (hourly)", "Normalised utility")):
    for k, (src, tg) in enumerate((("A", "B"), ("B", "A"))):
        for j, (f, nm) in enumerate(fams):
            yv = len(fams) - j + (0.18 if k == 0 else -0.18)
            i_, e_ = get(f"{f}@{src}", src, metric), get(f"{f}@{src}", tg, metric)
            ax.plot([e_, i_], [yv, yv], color=SITE_COLOR[src], lw=1.5, alpha=0.6)
            ax.scatter([i_], [yv], color=SITE_COLOR[src], s=36, zorder=3, label=f"train {src} -> test {src}" if j == 0 else None)
            ax.scatter([e_], [yv], facecolor="white", edgecolor=SITE_COLOR[src], s=36, lw=1.8, zorder=3,
                       label=f"train {src} -> test {tg}" if j == 0 else None)
    ax.set_title(lab); ax.set_yticks(range(len(fams), 0, -1)); ax.set_yticklabels([n for _, n in fams])
fig.suptitle("Learned models lose ground at the other hospital; the best one loses most (filled = tested at training hospital, open = at the other)",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, FIGURES / "04_internal_vs_external.png")

# Fig 2: adaptation strategies (utility + AUPRC), both directions
strategies = [("lgbm@{s}", "Source model (no adaptation)"), ("lgbm_noproc@{s}", "Drop measurement-process features"),
              ("lgbm_sitenorm@{s}", "Site-wise normalisation"), ("lgbm_sitenorm_noproc@{s}", "Site-norm + drop process"),
              ("lgbm_iw@{s}>{t}", "Importance weighting"), ("recal_5pct@{s}>{t}", "Recalibrate + re-threshold on 5% target"),
              ("ft_continue_5pct@{s}>{t}", "Fine-tune on 5% target (continue boosting)"),
              ("ft_pooled_5pct@{s}>{t}", "Pooled source + 5% target"), ("ft_pooled_25pct@{s}>{t}", "Pooled source + 25% target"),
              ("lgbm@AB", "Trained on both hospitals (reference)"), ("lgbm@{t}", "Local model (trained at target)")]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
for ax, metric, lab in zip(axes, ("utility", "auprc"), ("Normalised utility on target test", "AUPRC on target test")):
    for k, (s, tg) in enumerate((("A", "B"), ("B", "A"))):
        vals = [get(e.format(s=s, t=tg), tg, metric) for e, _ in strategies]
        yy_ = np.arange(len(strategies))[::-1] + (0.2 if k == 0 else -0.2)
        ax.barh(yy_, vals, height=0.38, color=SITE_COLOR[s], label=f"{s} -> {tg}")
        for yv, v in zip(yy_, vals):
            if np.isfinite(v):
                ax.text(v + 0.003, yv, f"{v:.3f}", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(np.arange(len(strategies))[::-1]); ax.set_yticklabels([n for _, n in strategies], fontsize=8)
    ax.set_title(lab)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, ["Train A, deploy at B", "Train B, deploy at A"], loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, FIGURES / "04_adaptation_strategies.png")

# Fig 3: how much target data is needed
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
fr = [2, 5, 10, 25]
for ax, (s, tg) in zip(axes, (("A", "B"), ("B", "A"))):
    for j, (pre, nm) in enumerate((("ft_targetonly", "Target-only model"), ("ft_continue", "Continue boosting source"),
                                   ("ft_pooled", "Pooled source + slice"), ("recal", "Recalibrate + re-threshold"))):
        v = [get(f"{pre}_{f}pct@{s}>{tg}", tg) for f in fr]
        ax.plot(fr, v, marker="o", ms=5, color=SERIES[[2, 3, 6, 4][j]], label=nm)
    ax.axhline(get(f"lgbm@{s}", tg), color=SITE_COLOR[s], ls="--", lw=1.2, label=f"Source model as-is ({s})")
    ax.axhline(get(f"lgbm@{tg}", tg), color="#666666", ls=":", lw=1.2, label=f"Local model (all {tg} training data)")
    ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels([f"{f}%" for f in fr])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(f"Share of hospital {tg} training patients labelled"); ax.set_ylabel("Normalised utility")
    ax.set_title(f"{s} -> {tg}")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, [x.replace(" (A)", "").replace(" (all B training data)", " (all target training data)") for x in l_], loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, FIGURES / "04_finetune_curve.png")

# Fig 4: calibration (reliability) for LightGBM A->B and B->A
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (s, tg) in zip(axes, (("A", "B"), ("B", "A"))):
    for col, ev, lab, c in ((f"lgbm@{s}", s, f"internal ({s} test)", SITE_COLOR[s]),
                            (f"lgbm@{s}", tg, f"external ({tg} test)", SITE_COLOR[tg]),
                            (f"recal_5pct@{s}>{tg}", tg, f"external, recalibrated on 5% of {tg}", SERIES[2])):
        if col not in P.columns:
            continue
        m = mask(ev, TEST_FOLD)
        mp, ob, _ = M.calibration_curve_q(y[m], P[col].to_numpy()[m], 15)
        ax.plot(mp, ob, marker="o", ms=4, color=c, label=lab)
    lim = 0.25
    ax.plot([0, lim], [0, lim], color="#999999", lw=1, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability (quantile bins)"); ax.set_ylabel("Observed label rate")
    ax.set_title(f"Calibration, LightGBM trained on {s}"); ax.legend(fontsize=8)
fig.tight_layout()
save(fig, FIGURES / "04_calibration.png")

# Fig 5: decision curves (row-level), A->B
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
pts = np.linspace(0.005, 0.25, 60)
for ax, (s, tg) in zip(axes, (("A", "B"), ("B", "A"))):
    m = mask(tg, TEST_FOLD)
    for col, lab, c in ((f"lgbm@{tg}", f"Local LightGBM ({tg})", "#666666"), (f"lgbm@{s}", f"Transferred LightGBM ({s})", SITE_COLOR[s]),
                        (f"recal_5pct@{s}>{tg}", "Transferred + recalibrated", SERIES[2]), (f"news2@{s}", "NEWS2-style", SERIES[4])):
        if col in P.columns:
            nb, nb_all = M.net_benefit(y[m], P[col].to_numpy()[m], pts)
            ax.plot(pts, nb, color=c, label=lab, lw=1.6 if "Local" in lab else 2)
    ax.plot(pts, nb_all, color="#bbbbbb", lw=1, label="Alert everyone"); ax.axhline(0, color="#999999", lw=1, label="Alert no one")
    ax.set_ylim(-0.005, max(0.01, y[m].mean() * 1.05)); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curve on hospital {tg} (train {s})"); ax.legend(fontsize=7.5)
fig.tight_layout()
save(fig, FIGURES / "04_decision_curves.png")

# Fig 6: alert burden vs patient sensitivity
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (s, tg) in zip(axes, (("A", "B"), ("B", "A"))):
    m = np.flatnonzero(mask(tg, TEST_FOLD))
    for col, lab, c in ((f"lgbm@{tg}", f"Local LightGBM ({tg})", "#666666"), (f"lgbm@{s}", f"Transferred LightGBM ({s})", SITE_COLOR[s]),
                        (f"grud@{s}", f"Transferred GRU-D ({s})", SERIES[6]), (f"news2@{s}", "NEWS2-style", SERIES[4])):
        if col not in P.columns:
            continue
        sc = P[col].to_numpy()[m]
        xs, ys_ = [], []
        for q in np.linspace(0.5, 0.995, 25):
            th = np.quantile(sc, q)
            st = M.alert_stats(pid[m], t[m], sc >= th, sep[m], ts[m])
            xs.append(st["alerts_per_patient_day"]); ys_.append(st["patient_sensitivity_by_onset"])
        ax.plot(xs, ys_, color=c, label=lab, lw=1.6 if "Local" in lab else 2)
    ax.set_xscale("log"); ax.set_xlabel("Alerts per patient-day (log)"); ax.set_ylabel("Septic patients alerted by onset")
    ax.set_title(f"Alert burden on hospital {tg}"); ax.legend(fontsize=8)
fig.tight_layout()
save(fig, FIGURES / "04_alert_burden.png")

# Fig 7: utility vs threshold - the threshold shift
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, s in zip(axes, ("A", "B")):
    tg = "B" if s == "A" else "A"
    sc_all = P[f"lgbm@{s}"].to_numpy()
    grid = np.quantile(sc_all, np.linspace(0.5, 0.995, 80))
    for ev, f_, lab, c, ls in ((s, VAL_FOLD, f"{s} validation (threshold chosen here)", SITE_COLOR[s], "-"),
                               (tg, TEST_FOLD, f"{tg} test (deployment site)", SITE_COLOR[tg], "-")):
        idx = np.flatnonzero(mask(ev, f_))
        tb = M.UtilityTable(TAB.u_pos[idx], TAB.u_neg[idx], TAB.u_best[idx], TAB.u_best[idx].sum(), TAB.u_neg[idx].sum())
        u = [M.normalized_utility(tb, sc_all[idx] >= g) for g in grid]
        ax.plot(grid, u, color=c, ls=ls, label=lab)
        ax.axvline(grid[int(np.argmax(u))], color=c, lw=1, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Alert threshold (predicted probability, log)"); ax.set_ylabel("Normalised utility")
    ax.set_title(f"LightGBM trained on {s}: best threshold moves between hospitals"); ax.legend(fontsize=8)
fig.tight_layout()
save(fig, FIGURES / "04_threshold_shift.png")

print("evaluation complete:", R.height, "rows")
