"""The whole project as five stages. Each stage reads what the previous one
wrote, so any stage can be re-run on its own.

    1 clean        raw transactions.csv  -> data/processed/model_table.parquet
    2 base         walk-forward, base case            -> results/advances_base.parquet
    3 robustness   other assumptions and the 2008 crash -> results/advances_*.parquet
    4 diagnostics  unsold classifier, machine valuation, feature attributions
    5 report       every table and figure in the manuscript -> reports/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import report as R
from .experiment import BUDGETS, half_year_index, run_walk_forward
from .features import FEATURES, GROUPS
from .lending import BASE, SCENARIOS, book_metrics, shortfall_prob

ROOT = Path(__file__).resolve().parents[2]
RAW_DEFAULT = ROOT / "data" / "raw" / "transactions.csv"
MACRO = ROOT / "data" / "external" / "shiller_sp500_cpi_monthly.csv"


def find_raw():
    """transactions.csv anywhere under data/raw (e.g. inside the unzipped
    Figshare folder), else the default download location."""
    hits = sorted((ROOT / "data" / "raw").rglob("transactions.csv")) if (ROOT / "data" / "raw").exists() else []
    return hits[0] if hits else RAW_DEFAULT

PROCESSED, RESULTS, REPORTS = ROOT / "data" / "processed", ROOT / "results", ROOT / "reports"
HEADLINE_BUDGET = 0.01          # the flat 50% rule realises an LGD of about 1% in the base case
ROBUST_BUDGETS = (0.005, 0.01, 0.02)

# robustness runs: name -> arguments that differ from the base case
ROBUSTNESS = {
    "unsold_optimistic": dict(unsold=SCENARIOS["optimistic 0.75 (Aubry et al.)"]),
    "unsold_at_reserve": dict(unsold=SCENARIOS["at reserve 0.70"]),
    "unsold_pessimistic": dict(unsold=SCENARIOS["pessimistic 0.44"]),
    "selling_cost_5": dict(selling_cost=0.05),
    "selling_cost_15": dict(selling_cost=0.15),
    "crash_2008": dict(first_test="2008H2", last_test="2009H1", n_cal=1),
    **{"no_" + g.replace(" ", "_"): dict(features=[f for f in FEATURES if f not in cols])
       for g, cols in GROUPS.items()},
    # a loan is made long before any sale: drop what is only known at the sale (venue, market on the day)
    "no_sale_date_information": dict(features=[f for f in FEATURES
                                               if f not in GROUPS["market state"] + GROUPS["auction house"]]),
}
# unsold-value scenarios measured on works that returned to auction (built from the data, see reoffer.py)
RESALE_RUNS = {"unsold_resale_all": "resale, all returned works", "unsold_resale_sold": "resale, works that sold"}


def robustness_runs(table):
    """name -> arguments of run_walk_forward that differ from the base case."""
    from .reoffer import scenarios
    sc = scenarios(table)
    return {**ROBUSTNESS, **{name: dict(unsold=sc[key]) for name, key in RESALE_RUNS.items()}}


ROBUST_LABELS = {
    "base": "Base case: unsold work worth 44-70% of low estimate, 10% selling cost",
    "unsold_optimistic": "Unsold work worth 75% of low estimate",
    "unsold_at_reserve": "Unsold work worth 70% of low estimate",
    "unsold_pessimistic": "Unsold work worth 44% of low estimate",
    "selling_cost_5": "Selling cost 5%",
    "selling_cost_15": "Selling cost 15%",
    "crash_2008": "Crash test: 2008H2-2009H1, calibrated on the half-year before",
    "clean_hammer": "Base case, excluding sold lots whose hammer price was recovered with a weak fit",
    **{"no_" + g.replace(" ", "_"): "Model without the " + g + " features" for g in GROUPS},
    "no_sale_date_information": "Model without anything known only at the sale (auction house, market state)",
    "unsold_resale_all": "Unsold work worth what returned works fetched (failed again: base assumption on the new estimate)",
    "unsold_resale_sold": "Unsold work worth what returned works fetched (only those that sold)",
}


def _dirs():
    for p in (PROCESSED, RESULTS, REPORTS / "tables", REPORTS / "figures"):
        p.mkdir(parents=True, exist_ok=True)


def load_table():
    return pd.read_parquet(PROCESSED / "model_table.parquet")


# ------------------------------------------------------------------ 1 clean
def stage_clean(raw_path=RAW_DEFAULT):
    from .data import clean_transactions, filter_notes
    from .features import build_model_table
    _dirs()
    lots, macro = clean_transactions(raw_path, MACRO)
    table, filters = build_model_table(lots, macro)
    table.to_parquet(PROCESSED / "model_table.parquet", index=False)
    json.dump(filters, open(PROCESSED / "sample_filters.json", "w"), indent=1)
    json.dump(filter_notes(lots), open(PROCESSED / "filter_notes.json", "w"), indent=1)

    # what the raw file records, year by year (figure 1)
    y = lots.assign(year=lots.date.dt.year)
    g = y.groupby("year")
    rec = pd.DataFrame({"lots": g.size(), "share_sold": g.sold.mean(),
                        "share_premium_incl": g.apply(lambda x: (x.price_type == "Premium").sum() / max(x.sold.sum(), 1))})
    rec.to_csv(PROCESSED / "recording_by_year.csv")

    # quality of the hammer-price recovery
    from .data import is_round, published_schedule_check
    s = lots[lots.sold & lots.hammer.gt(0)]
    big3 = s.house.str.contains("Christie|Sotheby|Phillips", regex=True)
    prem, rep = s.price_type.eq("Premium"), s.hammer_source.eq("reported")
    q = {"premium_inclusive_lots": int(prem.sum()),
         "share_recovered_to_round_hammer": float(is_round(s.hammer[prem].to_numpy()).mean()),
         "share_recovered_big_three": float(is_round(s.hammer[prem & big3].to_numpy()).mean()),
         "share_round_among_reported_hammers": float(is_round(s.hammer[rep].to_numpy()).mean()),
         "hammer_source_counts": s.hammer_source.value_counts().to_dict(),
         "published_schedule_check": published_schedule_check(lots)}
    json.dump(q, open(PROCESSED / "hammer_recovery_quality.json", "w"), indent=1)
    return table, filters


# ------------------------------------------------------------------ 2 base
def stage_base(verbose=True):
    _dirs()
    adv, settings = run_walk_forward(load_table(), verbose=verbose)
    adv.to_parquet(RESULTS / "advances_base.parquet", index=False)
    settings.to_csv(RESULTS / "settings_base.csv", index=False)
    return adv, settings


# ------------------------------------------------------------------ 3 robustness
def stage_robustness(names=None, verbose=True):
    """Re-run the whole walk-forward (training, calibration, test) under each
    alternative assumption, for the flat rule and the main model."""
    _dirs()
    table = load_table()
    runs = robustness_runs(table)
    for name in (names or runs):
        t0 = time.time()
        adv, settings = run_walk_forward(table, budgets=ROBUST_BUDGETS, policies=["flat", "gbm"],
                                         verbose=False, **runs[name])
        adv = adv[[c for c in adv.columns if not c.startswith("gbm_p")]]
        adv.to_parquet(RESULTS / f"advances_{name}.parquet", index=False)
        settings.to_csv(RESULTS / f"settings_{name}.csv", index=False)
        if verbose:
            print(f"{name}: {len(adv)} test lots, {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ 4 diagnostics
def stage_diagnostics(verbose=True):
    from .diagnostics import run_diagnostics
    _dirs()
    table = load_table()
    run_diagnostics(table).to_parquet(RESULTS / "diagnostics.parquet", index=False)
    attributions(table).to_csv(RESULTS / "attributions.csv", index=False)


FEATURE_LABELS = {
    "log_est_low": "Size of the low estimate", "est_spread": "Width of the estimate range",
    "log_area": "Size of the work", "work_age": "Age of the work", "artist_age": "Age of the artist",
    "a_n_prior": "Artist: lots ever offered", "a_years_active": "Artist: years at auction",
    "a_n_3y": "Artist: lots sold, last 3 years", "a_mean_ratio_3y": "Artist: price vs estimate, last 3 years",
    "a_std_ratio_3y": "Artist: dispersion of price vs estimate", "a_sell_through_2y": "Artist: sell-through, last 2 years",
    "a_n_offered_2y": "Artist: lots offered, last 2 years", "est_vs_history": "Estimate vs artist's own price history",
    "a_price_trend": "Artist: price trend", "h_mean_ratio_2y": "House: price vs estimate, last 2 years",
    "h_sell_through_2y": "House: sell-through, last 2 years", "m_sell_through_6m": "Market: sell-through, last 6 months",
    "m_mean_ratio_6m": "Market: price vs estimate, last 6 months", "g_sell_through_6m": "Medium: sell-through, last 6 months",
    "sp500_ret_6m": "S&P 500 return, last 6 months", "long_rate": "Long-term interest rate",
    "has_provenance": "Provenance recorded", "untitled": "Untitled work", "is_3d": "Three-dimensional work",
    "genre": "Medium", "material_code": "Material", "house": "Auction house", "ccy": "Sale currency",
    "sale_month": "Month of sale",
}


def attributions(table, advance=0.50, explain_from="2013H1"):
    """Which features move the predicted shortfall probability at a 50%
    advance. One model is trained on lots before `explain_from` and
    explained (exact TreeSHAP, in log-odds) on the lots after it."""
    from .models import fit_gbm, tune_gbm
    X = table[[f"f_{c}" for c in FEATURES]].copy()
    X.columns = FEATURES
    sold, ratio = table.o_sold.to_numpy(), np.exp(table.o_log_ratio_sold.to_numpy())
    y = shortfall_prob(advance, sold, ratio)
    cut = int(explain_from[:4]) * 2 + int(explain_from[-1]) - 1
    period = half_year_index(table.date)
    tr, te = np.flatnonzero(period < cut), np.flatnonzero(period >= cut)
    params = tune_gbm(X.iloc[tr], y[tr], table.date.to_numpy()[tr])
    model = fit_gbm(X.iloc[tr], y[tr], params)
    contrib = model.predict(X.iloc[te], pred_contrib=True)[:, :-1]
    rows = []
    for j, f in enumerate(FEATURES):
        v = X.iloc[te][f]
        direction = ""
        if v.dtype.kind in "fi" and v.notna().sum() > 100:
            rho = pd.Series(contrib[:, j]).corr(pd.Series(v.to_numpy()), method="spearman")
            direction = ("higher = riskier" if rho > 0.2 else "higher = safer" if rho < -0.2 else "mixed")
        rows.append({"feature": f, "label": FEATURE_LABELS[f], "mean_abs_shap": float(np.abs(contrib[:, j]).mean()),
                     "direction": direction})
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ 5 report
def _house_group(h):
    return np.select([h.str.contains("Christie"), h.str.contains("Sotheby"), h.str.contains("Phillips")],
                     ["Christie's", "Sotheby's", "Phillips"], "Other houses")


def stage_report(n_boot=1000, verbose=True):
    """Write every table and figure, and reports/results.json with the
    numbers quoted in the manuscript."""
    from sklearn.metrics import roc_auc_score
    import statsmodels.api as sm
    from .diagnostics import r2
    _dirs()
    T, F = REPORTS / "tables", REPORTS / "figures"
    table = load_table()
    table["house_group"] = _house_group(table.house)
    table["price_band"] = pd.cut(table.est_low_usd_real, [0, 1e4, 5e4, 2.5e5, 1e6, np.inf],
                                 labels=["under $10k", "$10k-50k", "$50k-250k", "$250k-1m", "over $1m"])
    table["weak_hammer"] = table.sold & table.hammer_source.isin(["inferred_weak", "assumed"])
    extra = ["house_group", "price_band", "genre", "weak_hammer"]
    d = R.outcomes(pd.read_parquet(RESULTS / "advances_base.parquet"), table, extra)
    b = HEADLINE_BUDGET
    res = {"sample": json.load(open(PROCESSED / "sample_filters.json")),
           "hammer_recovery": json.load(open(PROCESSED / "hammer_recovery_quality.json"))}
    if (PROCESSED / "filter_notes.json").exists():
        res["filter_notes"] = json.load(open(PROCESSED / "filter_notes.json"))
    res["sample"].update({"artists": int(table.artist.nunique()), "houses": int(table.house.nunique()),
                          "share_sold": float(table.sold.mean()), "test_lots": int(len(d)),
                          "test_periods": sorted(d.period.unique().tolist()),
                          "test_value_usd_bn": float(d.est_low_usd_real.sum() / 1e9)})
    v = d.est_low_usd_real.sort_values(ascending=False)
    res["sample"]["value_share_top_1pct"] = float(v.iloc[: len(v) // 100].sum() / v.sum())
    res["sample"]["value_share_top_10pct"] = float(v.iloc[: len(v) // 10].sum() / v.sum())

    # table 1: sample description by year
    desc = table.assign(year=table.date.dt.year).groupby("year").agg(
        lots=("sold", "size"), share_sold=("sold", "mean"), median_low_estimate_usd=("est_low_usd_real", "median"),
        median_hammer_to_low=("hammer_to_low", "median"), share_sold_below_low=("hammer_to_low", lambda x: (x.dropna() < 1).mean()))
    desc.to_csv(T / "sample_by_year.csv")

    # table 2: main results
    main = R.main_table(d)
    main.to_csv(T / "main_results.csv", index=False)
    fixed = pd.DataFrame([{"advance": a, **R.fixed_rule(d, a)} for a in (0.40, 0.50, 0.60, 0.70)])
    fixed.to_csv(T / "fixed_rules.csv", index=False)
    res["fixed_50"] = R.fixed_rule(d, 0.50)
    res["headline"] = main[main.budget == b].set_index("policy").to_dict("index")

    # confidence intervals (dollar-weighted, and with every loan the same size)
    ci = {}
    for bb in BUDGETS:
        for pol in ("gbm", "est_only", "linear", "two_tier"):
            ci[f"{pol}_{bb:g}"] = R.bootstrap_gain(d, pol, bb, n_boot)
    eq = d.assign(est_low_usd_real=1.0)
    ci["gbm_0.01_equal_weight"] = R.bootstrap_gain(eq, "gbm", b, n_boot)
    res["bootstrap"] = {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in x.items()} for k, x in ci.items()}
    pd.DataFrame([{"case": k, "extra_credit_pp": x["extra_credit_pp"], "ci_low": x["extra_credit_ci"][0],
                   "ci_high": x["extra_credit_ci"][1], "lgd_vs_flat": x["lgd_vs_flat"],
                   "lgd_ci_low": x["lgd_vs_flat_ci"][0], "lgd_ci_high": x["lgd_vs_flat_ci"][1],
                   "share_bootstrap_positive": x["share_positive"]} for k, x in ci.items()]).to_csv(T / "bootstrap_gain.csv", index=False)

    # is the full model better than each simpler benchmark? paired intervals on the same resampled days
    paired = pd.DataFrame([{"budget": bb, "model": "gbm", "benchmark": other, **R.paired_gain(d, "gbm", other, bb, n_boot)}
                           for bb in BUDGETS for other in ("est_only", "linear", "two_tier")])
    paired.to_csv(T / "paired_comparison.csv", index=False)
    res["paired"] = {f"gbm_vs_{r.benchmark}_{r.budget:g}": {"difference_pp": r.difference_pp, "ci": [r.ci_low, r.ci_high],
                                                           "share_positive": r.share_positive} for r in paired.itertuples()}
    res["loss_sources"] = R.loss_sources(d, b)
    res["concentration"] = R.concentration(d, b)

    # per period, risk deciles, subgroups, stale appraisal
    per = R.by_period(d, b); per.to_csv(T / "by_period.csv", index=False)
    res["by_period"] = {"half_years": int(len(per)),
                        "gbm_ahead_of_flat": int((per.gbm_extra_credit_pp > 0).sum()),
                        "est_only_ahead_of_flat": int((per.est_only_extra_credit_pp > 0).sum()),
                        "gbm_ahead_of_est_only": int((per.gbm_extra_credit_pp > per.est_only_extra_credit_pp).sum()),
                        "gbm_lgd_range": [float(per.gbm_lgd.min()), float(per.gbm_lgd.max())],
                        "fixed_50_lgd_range": [float(per.fixed_50_lgd.min()), float(per.fixed_50_lgd.max())]}
    dec = R.risk_deciles(d, b); dec.to_csv(T / "risk_deciles.csv", index=False)
    res["deciles"] = {"unsold_safest": float(dec.unsold_share.iloc[0]), "unsold_riskiest": float(dec.unsold_share.iloc[-1]),
                      "lgd50_safest": float(dec.lgd_at_50_equal_weight.iloc[0]), "lgd50_riskiest": float(dec.lgd_at_50_equal_weight.iloc[-1]),
                      "advance_safest": float(dec.model_advance.iloc[0]), "advance_riskiest": float(dec.model_advance.iloc[-1])}
    groups = pd.concat([R.by_group(d, c, b).assign(split=c) for c in extra[:3]], ignore_index=True)
    groups.to_csv(T / "by_group.csv", index=False)
    stale = R.stale_appraisal(d, budget=b); stale.to_csv(T / "stale_appraisal.csv", index=False)
    a = d[f"gbm_{b:g}"]
    res["advance_distribution"] = {q: float(a.quantile(float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")}
    st = pd.read_csv(RESULTS / "settings_base.csv")
    res["threshold_gbm_headline"] = st[(st.policy == "gbm") & np.isclose(st.budget, b)].threshold.describe()[["min", "50%", "max"]].to_dict()
    res["tuned_gbm"] = st[st.policy == "gbm"].drop_duplicates("period")[["num_leaves", "n_estimators"]].describe().loc[["min", "50%", "max"]].to_dict()

    # what unsold works fetched when they returned to auction: the data's own evidence on the key assumption
    from . import reoffer
    back, _ = reoffer.reoffered_unsold(table)
    back.to_csv(T / "reoffered_unsold.csv", index=False)
    res["reoffer"] = reoffer.summary(table)
    resale = reoffer.scenarios(table)

    # what if the lender's assumption about unsold works is wrong (base-case policy, other truth)
    est, sold, ratio = R._arr(d)
    mis = []
    for name, u in {**SCENARIOS, **resale}.items():
        row = {"truth": name, "fixed_50": book_metrics(0.5, est, sold, ratio, 0.10, u)["lgd"]}
        for pol in ("flat", "gbm"):
            row[pol] = book_metrics(d[f"{pol}_{b:g}"].to_numpy(), est, sold, ratio, 0.10, u)["lgd"]
        mis.append(row)
    pd.DataFrame(mis).to_csv(T / "misspecified_unsold_value.csv", index=False)
    res["reoffer"]["fixed_50_lgd"] = {row["truth"]: row["fixed_50"] for row in mis if row["truth"].startswith("resale")}

    # robustness: everything re-run under each alternative
    rob = []
    runs = robustness_runs(table)
    for name in ["base", "clean_hammer", *runs]:
        f = RESULTS / f"advances_{'base' if name == 'clean_hammer' else name}.parquet"
        if not f.exists():
            continue
        kw = runs.get(name, {})
        u, c = kw.get("unsold", BASE), kw.get("selling_cost", 0.10)
        dd = R.outcomes(pd.read_parquet(f), table, ["weak_hammer"])
        if name == "clean_hammer":
            dd = dd[~dd.weak_hammer]
        e2, s2, r2_ = R._arr(dd)
        for bb in ROBUST_BUDGETS:
            g = R.gain_over_flat(dd[f"gbm_{bb:g}"].to_numpy(), e2, s2, r2_, c, u)
            fl = book_metrics(dd[f"flat_{bb:g}"].to_numpy(), e2, s2, r2_, c, u)
            rob.append({"run": name, "label": ROBUST_LABELS[name], "budget": bb, "test_lots": len(dd),
                        "fixed_50_lgd": book_metrics(0.5, e2, s2, r2_, c, u)["lgd"],
                        "flat_credit": fl["credit_share"], "flat_lgd": fl["lgd"],
                        "gbm_credit": g["credit_share"], "gbm_lgd": g["lgd"],
                        "extra_credit_pp": g["extra_credit_pp"], "lgd_vs_flat": g["lgd_vs_flat"]})
    rob = pd.DataFrame(rob); rob.to_csv(T / "robustness.csv", index=False)

    # diagnostics in the spirit of Aubry et al. (2023)
    dg = pd.read_parquet(RESULTS / "diagnostics.parquet").merge(
        table[["lot_id", "o_sold", "hammer_usd_real", "est_low_usd_real", "est_high_usd_real"]], on="lot_id")
    s = dg[dg.o_sold]
    y = np.log(s.hammer_usd_real)
    mid = np.log(np.sqrt(s.est_low_usd_real * s.est_high_usd_real.fillna(s.est_low_usd_real * 1.4)))
    ols = sm.OLS(y - mid, sm.add_constant(s.price_gbm - mid)).fit(cov_type="HC1")
    dg["gap"] = dg.price_gbm - np.log(np.sqrt(dg.est_low_usd_real * dg.est_high_usd_real.fillna(dg.est_low_usd_real * 1.4)))
    res["diagnostics"] = {
        "auc_unsold_gbm": float(roc_auc_score(~dg.o_sold, dg.p_unsold_gbm)),
        "auc_unsold_estimate_only": float(roc_auc_score(~dg.o_sold, dg.p_unsold_est)),
        "r2_price_gbm": float(r2(y, s.price_gbm)), "r2_price_hedonic": float(r2(y, s.price_hedonic)),
        "r2_price_mid_estimate": float(r2(y, mid)), "r2_price_low_estimate": float(r2(y, np.log(s.est_low_usd_real))),
        "bias_coef": float(ols.params.iloc[1]), "bias_t": float(ols.tvalues.iloc[1]), "bias_r2": float(ols.rsquared),
        "unsold_by_quintile_of_ml_minus_estimate": (1 - dg.groupby(pd.qcut(dg.gap, 5, labels=False)).o_sold.mean()).round(4).tolist()}
    pd.Series(res["diagnostics"]).to_csv(T / "diagnostics.csv", header=["value"])

    # figures
    imp = pd.read_csv(RESULTS / "attributions.csv").fillna("")
    R.fig_recording(pd.read_csv(PROCESSED / "recording_by_year.csv"), F / "fig1_what_the_file_records.png")
    R.fig_frontier(d, main, ci, F / "fig3_lending_frontier.png")
    R.fig_deciles(dec, F / "fig4_risk_deciles.png")
    R.fig_periods(per, b, F / "fig6_lgd_by_half_year.png")
    R.fig_importance(imp, F / "fig5_risk_drivers.png")
    R.fig_reoffer(back, F / "fig2_reoffered_unsold.png")
    json.dump(res, open(REPORTS / "results.json", "w"), indent=1, default=float)
    if verbose:
        print(main[main.budget == b].round(4).to_string(index=False))
    return res


def run_all(raw_path=RAW_DEFAULT, from_stage=1, n_boot=1000):
    t0 = time.time()
    stages = [lambda: stage_clean(raw_path), stage_base, stage_robustness, stage_diagnostics,
              lambda: stage_report(n_boot)]
    for i, stage in enumerate(stages, start=1):
        if i >= from_stage:
            print(f"--- stage {i} ({time.time() - t0:.0f}s)", flush=True)
            stage()
    print(f"done in {time.time() - t0:.0f}s")
