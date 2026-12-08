"""Walk-forward experiment.

For each test half-year: train on the past, calibrate on the most recent
year, then set an advance rate for every lot in the test half-year.

Policies (all calibrated to the same loss budget on the same held-out year):
    flat      one advance rate for every lot (the industry practice)
    two_tier  one rate for works below $250,000 and one for works above (a rule of thumb, no model)
    est_only  gradient boosting that sees only the expert estimate
    linear    logistic regression (ridge penalty) on all lender features
    gbm       gradient boosting on all lender features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .features import ESTIMATE_ONLY, FEATURES
from .lending import (BASE, advance_from_curve, calibrate_threshold, flat_rate_for_budget,
                      shortfall_prob, two_tier_rates_for_budget)
from .models import (as_strings, fit_gbm, fit_logit, make_linear, predict_gbm, predict_logit,
                     tune_gbm, tune_logit)
from .splits import walk_forward

MENU = np.round(np.arange(0.30, 0.801, 0.05), 2)      # advance rates with a fitted model
GRID = np.round(np.arange(0.30, 0.801, 0.01), 2)      # advance rates a policy may choose
BUDGETS = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04)
POLICIES = ["flat", "two_tier", "est_only", "linear", "gbm"]
SIZE_CUT = 250_000                                    # low estimate (January 2015 USD) that separates the two tiers
TUNE_AT = 0.60                                        # advance rate used for tuning


def half_year_index(dates):
    """Integer half-year counter: 2009H1 -> 4018, 2009H2 -> 4019."""
    return (dates.dt.year * 2 + (dates.dt.month > 6)).to_numpy()


def half_year_label(i):
    return f"{i // 2}H{i % 2 + 1}"


def to_grid(curves):
    """Interpolate predicted loss curves from MENU to GRID, clip at zero and
    make them non-decreasing in the advance rate."""
    out = np.column_stack([np.interp(GRID, MENU, row) for row in curves]).T \
        if len(curves) < 2000 else _interp_fast(curves)
    return np.maximum.accumulate(np.clip(out, 0, None), axis=1)


def _interp_fast(curves):
    pos = np.clip(np.searchsorted(MENU, GRID, side="right") - 1, 0, len(MENU) - 2)
    w = (GRID - MENU[pos]) / (MENU[pos + 1] - MENU[pos])
    return curves[:, pos] * (1 - w) + curves[:, pos + 1] * w


def loss_curves(kind, features, Xtr, Ytr, dates_tr, others):
    """Fit one model per menu rate; return predicted curves on GRID for each
    frame in `others`, plus the tuned settings."""
    preds = [np.zeros((len(o), len(MENU))) for o in others]
    if kind == "gbm":
        params = tune_gbm(Xtr[features], Ytr[:, list(MENU).index(TUNE_AT)], dates_tr)
        for k in range(len(MENU)):
            m = fit_gbm(Xtr[features], Ytr[:, k], params)
            for p, o in zip(preds, others):
                p[:, k] = predict_gbm(m, o[features])
    else:
        pre, cat = make_linear(features)
        Ztr = sp.csr_matrix(pre.fit_transform(as_strings(Xtr[features], cat)))
        Zs = [sp.csr_matrix(pre.transform(as_strings(o[features], cat))) for o in others]
        params = tune_logit(Ztr, Ytr[:, list(MENU).index(TUNE_AT)], dates_tr)
        for k in range(len(MENU)):
            m = fit_logit(Ztr, Ytr[:, k], params["C"])
            for p, Z in zip(preds, Zs):
                p[:, k] = predict_logit(m, Z)
    return [to_grid(p) for p in preds], params


def run_walk_forward(table, unsold=BASE, selling_cost=0.10, budgets=BUDGETS,
                     first_test="2009H2", last_test=None, n_cal=2, features=FEATURES,
                     policies=POLICIES, verbose=True):
    """table: modelling sample (see features.model_table). Returns
    (advances, settings): one row per test lot with the advance rate each
    policy sets at each budget, and per fold, policy and budget the calibrated
    threshold (for the flat rule: the rate itself) and the tuned model settings."""
    X = table[[f"f_{c}" for c in features]].copy()
    X.columns = features
    sold = table.o_sold.to_numpy()
    ratio = np.exp(table.o_log_ratio_sold.to_numpy())
    est = table.est_low_usd_real.to_numpy()
    # target: probability that liquidation proceeds fall short of a loan of MENU[k] x estimate
    Y = shortfall_prob(MENU[None, :], sold[:, None], ratio[:, None], selling_cost, unsold)
    period = half_year_index(table.date)
    idx = lambda s: int(s[:4]) * 2 + int(s[-1]) - 1
    dates = table.date.to_numpy()
    rows, settings = [], []
    args = dict(selling_cost=selling_cost, unsold=unsold)
    for t, tr, ca, te in walk_forward(period, idx(first_test),
                                      None if last_test is None else idx(last_test), n_cal=n_cal):
        out = pd.DataFrame({"lot_id": table.lot_id.to_numpy()[te], "period": half_year_label(t)})
        curves, tuned = {}, {}
        for name, kind, feats in (("est_only", "gbm", ESTIMATE_ONLY), ("linear", "linear", features),
                                  ("gbm", "gbm", features)):
            if name not in policies:
                continue
            (c_cal, c_te), params = loss_curves(kind, feats, X.iloc[tr], Y[tr], dates[tr],
                                                [X.iloc[ca], X.iloc[te]])
            curves[name] = (c_cal, c_te)
            tuned[name] = params
        for b in budgets:
            tag = f"{b:g}"
            flat = flat_rate_for_budget(b, est[ca], sold[ca], ratio[ca], grid=GRID, **args)
            out[f"flat_{tag}"] = flat
            settings.append({"period": half_year_label(t), "policy": "flat", "budget": b, "threshold": flat})
            if "two_tier" in policies:
                a_small, a_big = two_tier_rates_for_budget(b, est[ca] >= SIZE_CUT, est[ca], sold[ca], ratio[ca],
                                                           grid=GRID, **args)
                out[f"two_tier_{tag}"] = np.where(est[te] >= SIZE_CUT, a_big, a_small)
                settings.append({"period": half_year_label(t), "policy": "two_tier", "budget": b,
                                 "threshold": a_small, "rate_above_cut": a_big})
            for name, (c_cal, c_te) in curves.items():
                lam = calibrate_threshold(b, c_cal, GRID, est[ca], sold[ca], ratio[ca], **args)
                out[f"{name}_{tag}"] = advance_from_curve(c_te, GRID, lam)
                settings.append({"period": half_year_label(t), "policy": name, "budget": b,
                                 "threshold": lam, **tuned[name]})
        if "gbm" in curves:      # predicted shortfall probability at each menu rate (risk ranking, demo)
            for a in MENU:
                out[f"gbm_p_{round(100 * a):d}"] = curves["gbm"][1][:, list(GRID).index(a)].astype("float32")
            out["gbm_pred_shortfall_50"] = out["gbm_p_50"]
        rows.append(out)
        if verbose:
            print(f"{half_year_label(t)}: train {len(tr):6d}  cal {len(ca):5d}  test {len(te):5d}", flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(settings)


def evaluate(advances, table, unsold=BASE, selling_cost=0.10, budgets=BUDGETS,
             policies=POLICIES, by=None):
    """Realised book metrics of each policy at each budget on the test lots."""
    from .lending import book_metrics
    d = advances.merge(table[["lot_id", "est_low_usd_real", "o_sold", "o_log_ratio_sold"]], on="lot_id")
    groups = [("all", d)] if by is None else list(d.groupby(by, observed=True))
    rows = []
    for key, g in groups:
        sold, ratio, est = g.o_sold.to_numpy(), np.exp(g.o_log_ratio_sold.to_numpy()), g.est_low_usd_real.to_numpy()
        for b in budgets:
            for p in policies:
                m = book_metrics(g[f"{p}_{b:g}"].to_numpy(), est, sold, ratio, selling_cost, unsold)
                rows.append({"group": key, "budget": b, "policy": p, **m})
    return pd.DataFrame(rows)
