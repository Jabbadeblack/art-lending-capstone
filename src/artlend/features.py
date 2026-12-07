"""Features a lender could know on the appraisal date.

Every history feature for a lot sold on date t uses only lots with a sale
date strictly before t (same-day lots are excluded as well), so nothing from
the auction being predicted, or from any later auction, can leak in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import UNSOLD_RECORDED_FROM

NUMERIC = [
    "log_est_low", "est_spread", "log_area", "work_age", "artist_age",
    "a_n_prior", "a_years_active", "a_n_3y", "a_mean_ratio_3y", "a_std_ratio_3y",
    "a_sell_through_2y", "a_n_offered_2y", "est_vs_history", "a_price_trend",
    "h_mean_ratio_2y", "h_sell_through_2y",
    "m_sell_through_6m", "m_mean_ratio_6m", "g_sell_through_6m",
    "sp500_ret_6m", "long_rate",
]
BINARY = ["has_provenance", "untitled", "is_3d"]
CATEGORICAL = ["genre", "material_code", "house", "ccy", "sale_month"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
# what a lender has without any model of the artist or the market
ESTIMATE_ONLY = ["log_est_low", "est_spread"]
# feature groups, for the ablation (each is removed in turn)
GROUPS = {
    "artist history": [f for f in NUMERIC if f.startswith("a_")] + ["est_vs_history"],
    "auction house": ["house", "h_mean_ratio_2y", "h_sell_through_2y"],
    "market state": ["m_sell_through_6m", "m_mean_ratio_6m", "g_sell_through_6m", "sp500_ret_6m",
                     "long_rate", "sale_month"],
    "traits of the work": ["log_area", "work_age", "artist_age", "has_provenance", "untitled", "is_3d",
                           "genre", "material_code", "ccy"],
}


def _trailing(d, key, days, cols):
    """Sum of `cols` over the trailing window [t - days, t) within `key`.

    Works on daily totals so that lots sold on the same day never see each
    other. `days=None` gives an expanding window over all earlier dates.
    """
    keys = key if isinstance(key, list) else [key]
    daily = d.groupby(keys + ["date"], observed=True)[cols].sum().reset_index()
    parts = []
    for _, g in daily.groupby(keys, observed=True, sort=False):
        g = g.sort_values("date").set_index("date")
        if days is None:
            roll = g[cols].cumsum().shift(1)
        else:
            roll = g[cols].rolling(f"{days}D", closed="left").sum()
        roll[keys] = g[keys]
        parts.append(roll.reset_index())
    out = pd.concat(parts, ignore_index=True)
    merged = d[keys + ["date"]].merge(out, on=keys + ["date"], how="left")
    merged.index = d.index
    return merged[cols].fillna(0.0)


def build_features(d, macro):
    """Return (features, outcomes) indexed like `d` (the full cleaned file)."""
    d = d.copy()
    d["_all"] = "market"
    rec = d.date >= UNSOLD_RECORDED_FROM          # period in which unsold lots are recorded
    has_ratio = d.sold & d.est_low.gt(0) & d.est_ccy_ok & d.hammer_to_low.between(0.2, 30)
    y = np.log(d.hammer_to_low.where(has_ratio))
    logp = np.log(d.hammer_usd_real.where(d.sold & d.hammer_usd_real.gt(0)))

    d["c_lot"] = 1.0
    d["c_ratio"] = has_ratio.astype(float)
    d["s_ratio"] = y.fillna(0.0)
    d["s_ratio2"] = (y ** 2).fillna(0.0)
    d["c_offered"] = rec.astype(float)
    d["c_sold_rec"] = (rec & d.sold).astype(float)
    d["c_price"] = logp.notna().astype(float)
    d["s_price"] = logp.fillna(0.0)
    d["first_date"] = d.groupby("artist").date.transform("min")

    f = pd.DataFrame(index=d.index)
    # ---- the lot and its appraisal -------------------------------------------
    f["log_est_low"] = np.log(d.est_low_usd_real.where(d.est_low_usd_real > 0))
    f["est_spread"] = np.log((d.est_high / d.est_low).where(d.est_high.ge(d.est_low) & d.est_low.gt(0)))
    area = (d.height * d.width).where((d.height > 0) & (d.width > 0))
    f["log_area"] = np.log(area)
    f["is_3d"] = d.depth.gt(0).astype(float)
    f["work_age"] = (d.date.dt.year - d.work_year).where(lambda s: s.between(0, 120))
    f["artist_age"] = (d.date.dt.year - d.birth_year).where(lambda s: s.between(15, 110))
    f["has_provenance"] = d.has_provenance.astype(float)
    f["untitled"] = d.title.str.contains(r"untitled|sans titre|ohne titel|senza titolo|sin t[ií]tulo",
                                         case=False, regex=True).astype(float)
    for c in ("genre", "material_code", "house", "ccy"):
        f[c] = d[c].astype("string").fillna("NA").astype("category")
    f["sale_month"] = d.date.dt.month.astype("string").astype("category")

    # ---- the artist's record before this sale ----------------------------------
    ever = _trailing(d, "artist", None, ["c_lot"])
    f["a_n_prior"] = np.log1p(ever.c_lot)
    f["a_years_active"] = (d.date - d.first_date).dt.days / 365.25
    a3 = _trailing(d, "artist", 3 * 365, ["c_ratio", "s_ratio", "s_ratio2"])
    f["a_n_3y"] = np.log1p(a3.c_ratio)
    mean3 = (a3.s_ratio / a3.c_ratio).where(a3.c_ratio >= 3)
    f["a_mean_ratio_3y"] = mean3
    f["a_std_ratio_3y"] = np.sqrt((a3.s_ratio2 / a3.c_ratio - mean3 ** 2).clip(lower=0)).where(a3.c_ratio >= 5)
    a2 = _trailing(d, "artist", 2 * 365, ["c_offered", "c_sold_rec"])
    f["a_n_offered_2y"] = np.log1p(a2.c_offered)
    f["a_sell_through_2y"] = (a2.c_sold_rec / a2.c_offered).where(a2.c_offered >= 5)
    # how ambitious is the estimate relative to the artist's own price history in this medium
    ag5 = _trailing(d, ["artist", "genre"], 5 * 365, ["c_price", "s_price"])
    hist = (ag5.s_price / ag5.c_price).where(ag5.c_price >= 3)
    f["est_vs_history"] = f.log_est_low - hist
    a1 = _trailing(d, "artist", 365, ["c_price", "s_price"])
    a36 = _trailing(d, "artist", 3 * 365, ["c_price", "s_price"])
    recent = (a1.s_price / a1.c_price).where(a1.c_price >= 3)
    older_n = a36.c_price - a1.c_price
    older = ((a36.s_price - a1.s_price) / older_n).where(older_n >= 3)
    f["a_price_trend"] = recent - older

    # ---- the auction house's record ---------------------------------------------
    h2 = _trailing(d, "house", 2 * 365, ["c_ratio", "s_ratio", "c_offered", "c_sold_rec"])
    f["h_mean_ratio_2y"] = (h2.s_ratio / h2.c_ratio).where(h2.c_ratio >= 20)
    f["h_sell_through_2y"] = (h2.c_sold_rec / h2.c_offered).where(h2.c_offered >= 20)

    # ---- the state of the market --------------------------------------------------
    m6 = _trailing(d, "_all", 183, ["c_ratio", "s_ratio", "c_offered", "c_sold_rec"])
    f["m_sell_through_6m"] = (m6.c_sold_rec / m6.c_offered).where(m6.c_offered >= 200)
    f["m_mean_ratio_6m"] = (m6.s_ratio / m6.c_ratio).where(m6.c_ratio >= 200)
    g6 = _trailing(d, "genre", 183, ["c_offered", "c_sold_rec"])
    f["g_sell_through_6m"] = (g6.c_sold_rec / g6.c_offered).where(g6.c_offered >= 100)
    prev_month = d.month - 1                      # last complete month before the sale
    sp = macro.sp500
    f["sp500_ret_6m"] = np.log(prev_month.map(sp) / (prev_month - 6).map(sp))
    f["long_rate"] = prev_month.map(macro.long_rate)

    out = pd.DataFrame({"sold": d.sold, "log_ratio_sold": y}, index=d.index)
    return f[FEATURES], out


def build_model_table(d, macro):
    """Modelling sample with features (prefix f_) and outcomes (prefix o_)."""
    from .data import modelling_sample
    f, out = build_features(d, macro)
    sample, log = modelling_sample(d)
    pos = pd.Series(d.index, index=d.lot_id).loc[sample.lot_id].to_numpy()
    table = pd.concat([sample.reset_index(drop=True),
                       f.loc[pos].reset_index(drop=True).add_prefix("f_"),
                       out.loc[pos].reset_index(drop=True).add_prefix("o_")], axis=1)
    return table, log
