"""Models that predict, for one advance rate, the probability of a shortfall.

Target for a lot at advance rate a: the probability that auction proceeds
net of selling costs fall short of a loan of a x low estimate (0 or 1 for a
sold lot, a number in [0, 1] for an unsold lot). One small model is fitted
per advance rate on the menu; together they give each lot a predicted
shortfall curve, from which the policy reads the highest advance rate whose
shortfall probability is below a common threshold.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BINARY, CATEGORICAL, NUMERIC

GBM_GRID = [
    dict(num_leaves=7, min_child_samples=200),
    dict(num_leaves=15, min_child_samples=100),
    dict(num_leaves=31, min_child_samples=50),
]
GBM_BASE = dict(learning_rate=0.05, n_estimators=500, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=0,
                deterministic=True, force_row_wise=True)


def time_ordered_holdout(dates, share=0.2):
    """Row positions of the earliest (1 - share) and the latest `share` by date."""
    d = np.asarray(dates).astype("datetime64[ns]").astype("int64")
    cut = np.quantile(d, 1 - share)
    return np.flatnonzero(d <= cut), np.flatnonzero(d > cut)


def tune_gbm(X, y, dates, objective="cross_entropy", grid=GBM_GRID):
    """Pick tree size and number of trees on the latest 20% of the training
    window (never on calibration or test data)."""
    fit_i, val_i = time_ordered_holdout(dates)
    best = None
    for params in grid:
        m = lgb.LGBMRegressor(objective=objective, **{**GBM_BASE, **params})
        stop = [lgb.early_stopping(40, verbose=False)]
        try:
            m.fit(X.iloc[fit_i], y[fit_i], eval_X=X.iloc[val_i], eval_y=y[val_i], callbacks=stop)
        except TypeError:                # LightGBM before 4.7 names the argument eval_set
            m.fit(X.iloc[fit_i], y[fit_i], eval_set=[(X.iloc[val_i], y[val_i])], callbacks=stop)
        score = m.best_score_["valid_0"][next(iter(m.best_score_["valid_0"]))]
        if best is None or score < best[0]:
            best = (score, {**params, "n_estimators": max(int((m.best_iteration_ or 500) * 1.1), 40)})
    return best[1]


def fit_gbm(X, y, params, objective="cross_entropy"):
    if objective == "cross_entropy" and float(np.max(y)) == 0.0:
        return None                      # no shortfalls at this advance rate in the window
    return lgb.LGBMRegressor(objective=objective, **{**GBM_BASE, **params}).fit(X, y)


def predict_gbm(model, X):
    return np.zeros(len(X)) if model is None else model.predict(X)


def make_linear(features):
    """Pre-processing for the classical benchmark: standardised numeric
    features with median imputation and missing-value indicators, one-hot
    categories (rare levels pooled)."""
    num = [c for c in features if c in NUMERIC + BINARY]
    cat = [c for c in features if c in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), cat),
    ])
    return pre, cat


def as_strings(X, cat):
    X = X.copy()
    for c in cat:
        X[c] = X[c].astype(str)
    return X


LOGIT_GRID = (0.01, 0.1, 1.0)      # inverse ridge penalty


def fit_logit(Z, y, C):
    """Logistic regression on a target in [0, 1]: each row enters once as a
    shortfall with weight y and once as no shortfall with weight 1 - y."""
    if float(np.max(y)) == 0.0:
        return None
    n = Z.shape[0]
    ZZ = sp.vstack([Z, Z]).tocsr() if sp.issparse(Z) else np.vstack([Z, Z])
    yy = np.r_[np.ones(n), np.zeros(n)]
    w = np.r_[y, 1 - y]
    keep = w > 0
    return LogisticRegression(C=C, max_iter=400).fit(ZZ[keep], yy[keep], sample_weight=w[keep])


def predict_logit(model, Z):
    return np.zeros(Z.shape[0]) if model is None else model.predict_proba(Z)[:, 1]


def tune_logit(Z, y, dates, grid=LOGIT_GRID):
    """Pick the penalty on the latest 20% of the training window."""
    fit_i, val_i = time_ordered_holdout(dates)
    best = None
    for C in grid:
        p = np.clip(predict_logit(fit_logit(Z[fit_i], y[fit_i], C), Z[val_i]), 1e-6, 1 - 1e-6)
        score = -np.mean(y[val_i] * np.log(p) + (1 - y[val_i]) * np.log(1 - p))
        if best is None or score < best[0]:
            best = (score, C)
    return {"C": best[1]}
