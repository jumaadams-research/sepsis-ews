"""Models and domain-adaptation strategies.

Baselines : qSOFA, NEWS2-style score, partial-SOFA rise (rule scores, Platt-calibrated on source validation)
            logistic regression on a compact, clinically motivated feature set
Main      : LightGBM on the full engineered feature table
            GRU-D (see gru_d.py) on the raw irregular series
Adaptation: site-wise robust normalisation, importance weighting via a domain
            classifier, dropping measurement-process features, and fine-tuning
            on a small labelled slice of the target hospital.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED

LGB_PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300,
    feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0,
    max_bin=63, verbose=-1, seed=SEED, num_threads=2,
)


# ----------------------------------------------------------------------------- rule scores
class PlattScore:
    """Turns a rule-based score into a probability with a 1-D logistic fit (monotone: AUROC unchanged)."""

    def __init__(self, col: str):
        self.col = col
        self.lr = LogisticRegression(C=1e4, max_iter=500)

    def fit(self, X: np.ndarray, y: np.ndarray, cols: list[str]):
        self.j = cols.index(self.col)
        self.lr.fit(np.nan_to_num(X[:, [self.j]]), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(np.nan_to_num(X[:, [self.j]]))[:, 1]


# ----------------------------------------------------------------------------- logistic regression
def fit_logreg(X, y, max_rows: int = 400_000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(len(y), max_rows), replace=False)
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))
    Xs = np.clip(np.nan_to_num(X[idx], nan=np.nan, posinf=np.nan, neginf=np.nan), -1e6, 1e6)
    pipe.fit(Xs, y[idx])
    return pipe


def predict_logreg(pipe, X):
    return pipe.predict_proba(np.clip(np.nan_to_num(X, nan=np.nan, posinf=np.nan, neginf=np.nan), -1e6, 1e6))[:, 1]


# ----------------------------------------------------------------------------- LightGBM
@dataclass
class LGBResult:
    booster: lgb.Booster
    best_iter: int
    history: dict = field(default_factory=dict)


def fit_lgb(X_tr, y_tr, X_va, y_va, w_tr=None, params=None, rounds: int = 2000,
            early: int = 100, init_model=None, feature_names=None) -> LGBResult:
    p = dict(LGB_PARAMS, **(params or {}))
    p["metric"] = "average_precision"
    dtr = lgb.Dataset(X_tr, y_tr, weight=w_tr, feature_name=feature_names or "auto", free_raw_data=True)
    hist: dict = {}
    cbs = [lgb.record_evaluation(hist)]
    valid = []
    if X_va is not None:
        valid = [lgb.Dataset(X_va, y_va, reference=dtr)]
        cbs.append(lgb.early_stopping(early, verbose=False))
    b = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=valid, callbacks=cbs, init_model=init_model)
    return LGBResult(b, b.best_iteration or b.current_iteration(), hist)


# ----------------------------------------------------------------------------- site-wise normalisation
class SiteRobustScaler:
    """Per-site (x - median) / IQR using each site's *unlabelled* rows.

    Applied to physiological value columns only; counts, indicators, scores and
    demographics are left untouched. Removes site-level location/scale shifts
    (calibration of devices/assays, case-mix level) while keeping within-site ranking.
    """

    def __init__(self, cols_idx: list[int]):
        self.cols_idx = cols_idx
        self.stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit_site(self, site: str, X: np.ndarray, max_rows: int = 300_000, seed: int = SEED):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), min(len(X), max_rows), replace=False)
        sub = X[np.ix_(idx, self.cols_idx)].astype(np.float64)
        med = np.nanmedian(sub, axis=0)
        iqr = np.nanpercentile(sub, 75, axis=0) - np.nanpercentile(sub, 25, axis=0)
        sd = np.nanstd(sub, axis=0)
        scale = np.where(iqr > 1e-6, iqr, np.where(sd > 1e-6, sd, 1.0))
        self.stats[site] = (np.nan_to_num(med).astype(np.float32), scale.astype(np.float32))
        return self

    def transform(self, site: str, X: np.ndarray) -> np.ndarray:
        med, scale = self.stats[site]
        out = X.copy()
        out[:, self.cols_idx] = (out[:, self.cols_idx] - med) / scale
        return out


# ----------------------------------------------------------------------------- importance weighting
def domain_weights(X_src, X_tgt, clip=(0.05, 20.0), max_rows: int = 200_000, seed: int = SEED,
                   feature_names=None):
    """w(x) = p(target|x)/p(source|x) * n_src/n_tgt, from a held-out-calibrated domain classifier.

    Returns (weights for X_src, domain-classifier AUROC on held-out rows, booster).
    """
    rng = np.random.default_rng(seed)
    i_s = rng.choice(len(X_src), min(len(X_src), max_rows), replace=False)
    i_t = rng.choice(len(X_tgt), min(len(X_tgt), max_rows), replace=False)
    X = np.vstack([X_src[i_s], X_tgt[i_t]]); d = np.r_[np.zeros(len(i_s)), np.ones(len(i_t))]
    perm = rng.permutation(len(d)); cut = int(0.8 * len(d))
    tr, va = perm[:cut], perm[cut:]
    p = dict(LGB_PARAMS, learning_rate=0.1, num_leaves=31, feature_fraction=0.7)
    res = fit_lgb(X[tr], d[tr], X[va], d[va], params=p, rounds=300, early=30, feature_names=feature_names)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(d[va], res.booster.predict(X[va]))
    ps = np.clip(res.booster.predict(X_src), 1e-4, 1 - 1e-4)
    w = (ps / (1 - ps)) * (len(i_s) / len(i_t))
    w = np.clip(w, *clip)
    return (w / w.mean()).astype(np.float32), float(auc), res.booster
