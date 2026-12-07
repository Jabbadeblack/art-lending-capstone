"""Supporting models: can a machine predict which lots fail to sell, and
how does a machine valuation compare with a hedonic regression and with the
auction house estimate? These mirror the tests in Aubry, Kraussl, Manso and
Spaenjers (2023) on public data."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .experiment import half_year_index, half_year_label
from .features import ESTIMATE_ONLY, FEATURES
from .models import GBM_BASE, as_strings, make_linear
from .splits import walk_forward

FIXED = {**GBM_BASE, "num_leaves": 15, "min_child_samples": 100, "n_estimators": 300}
ESTIMATE_BASED = ["log_est_low", "est_spread", "est_vs_history"]
NO_ESTIMATE = [f for f in FEATURES if f not in ESTIMATE_BASED]


def run_diagnostics(table, first_test="2009H2", verbose=False):
    """Walk-forward predictions for every test lot:
        p_unsold_gbm, p_unsold_est : probability of failing to sell
        price_gbm, price_hedonic   : log real hammer price without using the estimate
    Models are trained on all lots before the test half-year."""
    X = table[[f"f_{c}" for c in FEATURES]].copy()
    X.columns = FEATURES
    X["artist"] = table.artist.astype("category")
    sold = table.o_sold.to_numpy()
    logp = np.log(table.hammer_usd_real.to_numpy())
    period = half_year_index(table.date)
    first = int(first_test[:4]) * 2 + int(first_test[-1]) - 1
    price_feats = NO_ESTIMATE + ["artist"]
    rows = []
    for t, tr, ca, te in walk_forward(period, first, n_cal=1):
        past = np.concatenate([tr, ca])
        out = pd.DataFrame({"lot_id": table.lot_id.to_numpy()[te], "period": half_year_label(t)})
        for name, feats in (("gbm", FEATURES), ("est", ESTIMATE_ONLY)):
            clf = lgb.LGBMClassifier(**FIXED).fit(X.iloc[past][feats], (~sold[past]).astype(int))
            out[f"p_unsold_{name}"] = clf.predict_proba(X.iloc[te][feats])[:, 1]
        ps = past[sold[past]]
        reg = lgb.LGBMRegressor(**{**FIXED, "n_estimators": 600}).fit(X.iloc[ps][price_feats], logp[ps])
        out["price_gbm"] = reg.predict(X.iloc[te][price_feats])
        pre, cat = make_linear(NO_ESTIMATE)
        pre.transformers[1] = ("cat", pre.transformers[1][1], cat + ["artist"])
        hed = make_pipeline(pre, Ridge(alpha=1.0)).fit(as_strings(X.iloc[ps][price_feats], cat + ["artist"]), logp[ps])
        out["price_hedonic"] = hed.predict(as_strings(X.iloc[te][price_feats], cat + ["artist"]))
        rows.append(out)
        if verbose:
            print(half_year_label(t), flush=True)
    return pd.concat(rows, ignore_index=True)


def r2(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
