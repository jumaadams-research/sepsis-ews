"""Step 2 - train every model / adaptation strategy and cache hourly predictions.

Design (per hospital, patient-level hash folds):
    folds 0-2  train          fold 3  validation (early stopping, calibration, threshold)
    fold 4     test           -> internal test for the training site, external test for the other
Predictions for folds 3-4 of both sites are stored in data/processed/preds.parquet,
one column per experiment "<model>@<train>" (or "<model>@<src>><tgt>" for adaptation).
"""
import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from sepsis_ews import features as F  # noqa: E402
from sepsis_ews import models as Mdl  # noqa: E402
from sepsis_ews.config import LABEL, MODELS, PID, PROCESSED, ROOT, TEST_FOLD, VAL_FOLD  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="", help="comma list of experiment groups to run")
ap.add_argument("--fast", action="store_true", help="smoke mode: few rounds")
args = ap.parse_args()
ONLY = set(filter(None, args.only.split(",")))
ROUNDS = 60 if args.fast else 2000
MODELS.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- tracking
try:
    import mlflow
    mlflow.set_tracking_uri(f"file:{ROOT / 'mlruns'}")
    mlflow.set_experiment("sepsis-cross-hospital")
except Exception:  # pragma: no cover
    mlflow = None


def track(name: str, params: dict, metrics: dict):
    rec = {"run": name, "params": params, "metrics": metrics, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(ROOT / "reports" / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    if mlflow is not None:
        try:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        except Exception as e:  # tracking must never break training
            print("mlflow warning:", e)


# ----------------------------------------------------------------------------- data
t0 = time.time()
feat = pl.read_parquet(PROCESSED / "features.parquet")
COLS = F.feature_columns(feat)
PROC = set(F.process_columns(COLS))
X_all = feat.select(COLS).to_numpy().astype(np.float32)
X_all[~np.isfinite(X_all)] = np.nan
y_all = feat[LABEL].to_numpy().astype(np.int8)
site = feat["site"].to_numpy(); fold = feat["fold"].to_numpy(); tmask = feat["train_mask"].to_numpy()
pid = feat[PID].to_numpy()
print(f"loaded {X_all.shape} in {time.time() - t0:.0f}s; {len(COLS)} features ({len(PROC)} measurement-process)")

eval_rows = np.flatnonzero(np.isin(fold, [VAL_FOLD, TEST_FOLD]))
PRED_PATH = PROCESSED / "preds.parquet"
if PRED_PATH.exists():
    preds = pl.read_parquet(PRED_PATH)
    assert preds.height == len(eval_rows)
else:
    preds = feat[eval_rows].select([PID, "site", "t", "fold", LABEL, "is_septic", "t_sepsis", "onset_left_censored",
                                    "Age", "Gender", "unit", "iculos"])
done = set(preds.columns)
del feat  # free ~2 GB; everything below works on numpy arrays
import gc; gc.collect()


def store(name: str, p_eval: np.ndarray):
    global preds
    preds = preds.with_columns(pl.Series(name, p_eval.astype(np.float32)))
    preds.write_parquet(PRED_PATH)
    done.add(name)


def rows(s, folds, train_only=True):
    m = (site == s) & np.isin(fold, folds)
    if train_only:
        m &= tmask
    return np.flatnonzero(m)


def want(group: str, name: str) -> bool:
    return (not ONLY or group in ONLY) and name not in done


def col_idx(names):
    return [COLS.index(c) for c in names]


VALUE_COLS = [c for c in COLS if c not in PROC and not c.startswith(("sofa", "qsofa", "news2"))
              and c not in ("Age", "Gender", "unit", "iculos", "HospAdmTime")]
KEEP_NOPROC = [i for i, c in enumerate(COLS) if c not in PROC]


def fit_and_predict_lgb(name, tr, va, X=X_all, w=None, cols=None, init=None, rounds=ROUNDS, params=None,
                        transform=None, save_model=False, extra_params=None):
    """transform(rows, cols) -> array lets callers apply per-site normalisation lazily (memory-safe)."""
    cols = cols if cols is not None else list(range(X.shape[1]))
    get = transform or (lambda r, c: X[np.ix_(r, c)])
    t1 = time.time()
    res = Mdl.fit_lgb(get(tr, cols), y_all[tr], get(va, cols) if va is not None else None,
                      y_all[va] if va is not None else None, w_tr=w, rounds=rounds, init_model=init,
                      params=params, feature_names=[COLS[i] for i in cols])
    Xe = get(eval_rows, cols)
    p = res.booster.predict(Xe, num_iteration=res.best_iter)
    hist = res.history.get("valid_0", {}).get("average_precision", [np.nan])
    track(name, dict(n_train_rows=len(tr), n_features=len(cols), **(extra_params or {})),
          dict(best_iter=res.best_iter, val_auprc=max(hist) if va is not None else np.nan, fit_seconds=time.time() - t1))
    print(f"  {name}: {res.best_iter} rounds, val AUPRC {max(hist):.4f}, {time.time() - t1:.0f}s", flush=True)
    store(name, p)
    if save_model:
        res.booster.save_model(str(MODELS / f"{name.replace('@', '_at_').replace('>', '_to_')}.txt"),
                               num_iteration=res.best_iter)
    return res


TR, VA = [0, 1, 2], [VAL_FOLD]

# ============================================================================= 1. rule baselines
for s in ("A", "B"):
    for score in ("qsofa", "news2", "sofa_rise24"):
        name = f"{score}@{s}"
        if want("rules", name):
            va = rows(s, VA)
            m = Mdl.PlattScore(score).fit(X_all[va], y_all[va], COLS)
            store(name, m.predict(X_all[eval_rows]))
            print("  ", name)

# ============================================================================= 2. logistic regression
LR_IDX = col_idx(F.BASELINE_LR_FEATURES)
for s in ("A", "B"):
    name = f"logreg@{s}"
    if want("logreg", name):
        t1 = time.time()
        tr = rows(s, TR)
        pipe = Mdl.fit_logreg(X_all[np.ix_(tr, LR_IDX)], y_all[tr])
        store(name, Mdl.predict_logreg(pipe, X_all[np.ix_(eval_rows, LR_IDX)]))
        track(name, dict(n_features=len(LR_IDX)), dict(fit_seconds=time.time() - t1))
        print(f"  {name}: {time.time() - t1:.0f}s")

# ============================================================================= 3. LightGBM (source only)
for s in ("A", "B"):
    if want("lgbm", f"lgbm@{s}"):
        fit_and_predict_lgb(f"lgbm@{s}", rows(s, TR), rows(s, VA), save_model=True)
if want("lgbm", "lgbm@AB"):  # multi-site reference
    tr = np.r_[rows("A", TR), rows("B", TR)]; va = np.r_[rows("A", VA), rows("B", VA)]
    fit_and_predict_lgb("lgbm@AB", tr, va, save_model=True)

# ============================================================================= 4. domain adaptation
for s, tg in (("A", "B"), ("B", "A")):
    tr, va = rows(s, TR), rows(s, VA)
    tgt_unlab = rows(tg, TR, train_only=False)  # unlabelled target rows (labels never read)

    # 4a. ablation: drop measurement-process features
    name = f"lgbm_noproc@{s}"
    if want("adapt", name):
        fit_and_predict_lgb(name, tr, va, cols=KEEP_NOPROC)

    # 4b. site-wise robust normalisation (each site scaled with its own unlabelled statistics)
    name = f"lgbm_sitenorm@{s}"
    if want("adapt", name):
        sc = Mdl.SiteRobustScaler(col_idx(VALUE_COLS))
        sc.fit_site(s, X_all[rows(s, TR, False)]).fit_site(tg, X_all[tgt_unlab])
        def site_tf(r, c, sc=sc):
            out = np.empty((len(r), X_all.shape[1]), np.float32)
            for site_name in ("A", "B"):
                k = site[r] == site_name
                if k.any():
                    out[k] = sc.transform(site_name, X_all[r[k]])
            return out[:, c]
        fit_and_predict_lgb(name, tr, va, transform=site_tf, extra_params=dict(scaled_cols=len(VALUE_COLS)))
        fit_and_predict_lgb(f"lgbm_sitenorm_noproc@{s}", tr, va, transform=site_tf, cols=KEEP_NOPROC)

    # 4c. importance weighting with a domain classifier
    name = f"lgbm_iw@{s}>{tg}"
    if want("adapt", name):
        w, dauc, dclf = Mdl.domain_weights(X_all[tr], X_all[tgt_unlab], feature_names=COLS)
        imp = sorted(zip(dclf.feature_importance("gain"), COLS), reverse=True)[:25]
        json.dump({"domain_auc": dauc, "top_features": [[c, float(g)] for g, c in imp],
                   "weight_quantiles": np.quantile(w, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
                   "effective_sample_size_frac": float(w.sum() ** 2 / (w ** 2).sum() / len(w))},
                  open(ROOT / "reports" / "tables" / f"domain_classifier_{s}_vs_{tg}.json", "w"), indent=1)
        print(f"  domain classifier {s} vs {tg}: AUROC {dauc:.3f}")
        fit_and_predict_lgb(name, tr, va, w=w, extra_params=dict(domain_auc=dauc))
        # domain separability without process features (how much of the shift is measurement process?)
        _, dauc2, _ = Mdl.domain_weights(X_all[np.ix_(tr, KEEP_NOPROC)], X_all[np.ix_(tgt_unlab, KEEP_NOPROC)])
        d = json.load(open(ROOT / "reports" / "tables" / f"domain_classifier_{s}_vs_{tg}.json"))
        d["domain_auc_without_process_features"] = dauc2
        json.dump(d, open(ROOT / "reports" / "tables" / f"domain_classifier_{s}_vs_{tg}.json", "w"), indent=1)
        print(f"  domain classifier without process features: AUROC {dauc2:.3f}")

    # 4d. fine-tuning on a small labelled slice of the target hospital
    tgt_pids = np.unique(pid[rows(tg, TR, False)])
    rank = np.array([int(hashlib.md5(("slice" + p).encode()).hexdigest(), 16) % 10**9 for p in tgt_pids])
    tgt_pids = tgt_pids[np.argsort(rank)]  # nested slices: 2% subset of 5% subset of ...
    import lightgbm as lgb
    base_path = MODELS / f"lgbm_at_{s}.txt"
    for frac in (0.02, 0.05, 0.10, 0.25):
        sl = set(tgt_pids[: int(round(frac * len(tgt_pids)))])
        sl_rows = np.flatnonzero(np.isin(pid, list(sl)) & tmask)
        tag = f"{int(frac * 100)}pct"
        n_sep = int(len(np.unique(pid[sl_rows][y_all[sl_rows] == 1])))
        # (i) target-only model on the slice
        name = f"ft_targetonly_{tag}@{s}>{tg}"
        if want("finetune", name):
            fit_and_predict_lgb(name, sl_rows, None, rounds=min(ROUNDS, 300),
                                params=dict(num_leaves=31, min_data_in_leaf=100),
                                extra_params=dict(frac=frac, slice_patients=len(sl), slice_septic=n_sep))
        # (ii) continue boosting the source model on the slice
        name = f"ft_continue_{tag}@{s}>{tg}"
        if want("finetune", name):
            init = lgb.Booster(model_file=str(base_path))
            fit_and_predict_lgb(name, sl_rows, None, init=init, rounds=min(ROUNDS, 150),
                                params=dict(learning_rate=0.02, min_data_in_leaf=100),
                                extra_params=dict(frac=frac, slice_patients=len(sl)))
        # (iii) pooled source + slice, slice up-weighted to 30% of total weight
        name = f"ft_pooled_{tag}@{s}>{tg}"
        if want("finetune", name):
            trp = np.r_[tr, sl_rows]
            ws = np.r_[np.ones(len(tr)), np.full(len(sl_rows), 0.3 / 0.7 * len(tr) / len(sl_rows))].astype(np.float32)
            fit_and_predict_lgb(name, trp, va, w=ws, extra_params=dict(frac=frac, slice_patients=len(sl)))
        # remember slice membership for evaluation (recalibration / threshold on the slice)
        json.dump(sorted(sl), open(PROCESSED / f"slice_{tg}_{tag}.json", "w"))

print(f"done in {(time.time() - t0) / 60:.1f} min; experiments: {len(done) - 12}")
