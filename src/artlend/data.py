"""Cleaning of the public auction file (Lee et al., 2024, Figshare, CC BY 4.0).

Input : transactions.csv  (114,283 lots, 842 artists, 1960-2015)
Output: one tidy row per lot with
    - a sold flag (unsold lots are recorded consistently from October 2007 onwards),
    - the hammer price in sale currency (recovered from premium-inclusive
      prices where the file reports those),
    - estimates and prices in constant US dollars.

Three data problems are handled explicitly because each one would bias a
lender's risk estimate if ignored:

1. Regime break in what a "price" is. Until 2006 the file reports hammer
   prices; from 2007 most houses are reported with the buyer's premium
   included. Estimates always refer to the hammer price, so premium-inclusive
   prices overstate price / estimate by 12 to 25%. We invert the buyer's
   premium schedule. Schedules are not in the file, so for each house,
   currency and year we pick, from a library of candidate schedules, the one
   under which the recovered hammer prices are round numbers (auction bids
   move in round increments, so the right schedule is recognisable).
2. Survivorship. Before autumn 2007 only sold lots are recorded. The
   modelling sample therefore starts in October 2007; earlier sales are
   used only as price history.
3. Currencies and inflation. Estimates are quoted in the sale currency.
   We convert with the exchange rate implied by the file's own sold lots
   (price_usd / price in sale currency, monthly median) and deflate with the
   US CPI from the Shiller dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UNSOLD_RECORDED_FROM = pd.Timestamp("2007-10-01")

# genre codes in the raw file, identified from materials, artists and prices
GENRE_CODES = {"1": "Painting", "2": "Photograph", "3": "Work on paper", "4": "Print",
               "5": "Other", "6": "Other"}
GENRE_NAMES = {"sculpture": "Sculpture", "paintings": "Painting", "prints": "Print",
               "works on paper": "Work on paper", "photographs": "Photograph"}

INF = np.inf
# candidate buyer's premium schedules: (upper bound of hammer tranche, rate)
TIERED = {
    "25/20k-20/500k-12": [(20_000, .25), (500_000, .20), (INF, .12)],
    "25/50k-20/1M-12": [(50_000, .25), (1_000_000, .20), (INF, .12)],
    "25/75k-20/1.5M-12": [(75_000, .25), (1_500_000, .20), (INF, .12)],
    "25/100k-20/2M-12": [(100_000, .25), (2_000_000, .20), (INF, .12)],
    "25/200k-20/3M-12": [(200_000, .25), (3_000_000, .20), (INF, .12)],
    "25/25k-20/500k-12": [(25_000, .25), (500_000, .20), (INF, .12)],
    "25/15k-20/400k-12": [(15_000, .25), (400_000, .20), (INF, .12)],
    "25/30k-20/600k-12": [(30_000, .25), (600_000, .20), (INF, .12)],
    "20/100k-12": [(100_000, .20), (INF, .12)],
    "20/200k-12": [(200_000, .20), (INF, .12)],
    "20/500k-12": [(500_000, .20), (INF, .12)],
}
FLAT = {f"flat {int(r * 1000) / 10:g}%": [(INF, r)] for r in
        (.10, .12, .15, .16, .17, .175, .18, .19, .20, .21, .22, .225, .23, .24,
         .25, .26, .27, .28, .29, .30)}
SCHEDULES = {**TIERED, **FLAT}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def invert_premium(price_incl, tiers):
    """Hammer price h such that h + premium(h) = price_incl."""
    p = np.asarray(price_incl, dtype=float)
    out = np.full(p.shape, np.nan)
    prev_h = prev_p = 0.0
    for upper, rate in tiers:
        top_p = prev_p + (upper - prev_h) * (1 + rate)
        m = (p > prev_p) & (p <= top_p)
        out[m] = prev_h + (p[m] - prev_p) / (1 + rate)
        prev_h, prev_p = upper, top_p
    return out


def is_round(h, tol=0.01):
    """True if h is a multiple of one tenth of its order of magnitude
    (22,000 -> multiple of 1,000). Auction increments satisfy this."""
    h = np.asarray(h, dtype=float)
    ok = np.isfinite(h) & (h >= 1000)
    step = np.full(h.shape, np.nan)
    step[ok] = 10.0 ** (np.floor(np.log10(h[ok])) - 1)
    r = h / step
    return ok & (np.abs(r - np.round(r)) < tol)


def _best_schedule(prices):
    prices = prices[prices >= 1300]
    if len(prices) == 0:
        return None, np.nan
    scores = {k: is_round(invert_premium(prices, t)).mean() for k, t in SCHEDULES.items()}
    best = max(scores, key=scores.get)
    return best, scores[best]


def recover_hammer(df, min_cell=40, good=0.80):
    """Add hammer price (sale currency) for sold lots.

    df needs: price_local, price_type ('Hammer'/'Premium'), house, ccy, date.
    Returns hammer, hammer_source, premium_schedule, schedule_round_share.
    """
    hammer = pd.Series(np.nan, index=df.index)
    source = pd.Series(pd.NA, index=df.index, dtype="object")
    sched = pd.Series(pd.NA, index=df.index, dtype="object")
    share = pd.Series(np.nan, index=df.index)

    rep = df.price_type.eq("Hammer")
    hammer[rep] = df.loc[rep, "price_local"]
    source[rep] = "reported"

    prem = df[df.price_type.eq("Premium")]
    year = prem.date.dt.year
    quarter = prem.date.dt.to_period("Q").astype(str)
    # premium schedules change on specific dates, so start with narrow cells
    levels = [([prem.house, prem.ccy, quarter], 25), ([prem.house, prem.ccy, year], min_cell),
              ([prem.house, prem.ccy], min_cell), ([prem.ccy, year], min_cell),
              ([prem.ccy], min_cell)]
    done = pd.Series(False, index=prem.index)
    for keys, min_n in levels:
        todo = prem[~done]
        if todo.empty:
            break
        for _, idx in prem.groupby(keys, sort=False).groups.items():
            pending = idx[~done.loc[idx].to_numpy()]
            if len(idx) < min_n or len(pending) == 0:
                continue
            name, sc = _best_schedule(prem.loc[idx, "price_local"].to_numpy(float))
            if name is None:
                continue
            h = invert_premium(prem.loc[pending, "price_local"].to_numpy(float), SCHEDULES[name])
            hammer[pending], sched[pending], share[pending] = h, name, sc
            source[pending] = "inferred" if sc >= good else "inferred_weak"
            done[pending] = True
    # lot-level repair: a house changes schedule mid-quarter, so if a lot's
    # recovered hammer is not round, try the other schedules that house used
    used = (pd.DataFrame({"house": prem.house, "ccy": prem.ccy, "s": sched.loc[prem.index]})
            .dropna().groupby(["house", "ccy"]).s.agg(lambda x: list(x.value_counts().index)))
    not_round = prem.index[done.to_numpy() & ~is_round(hammer.loc[prem.index].to_numpy(float))
                           & (prem.price_local.to_numpy(float) >= 1300)]
    for i in not_round:
        for name in used.get((prem.house.at[i], prem.ccy.at[i]), []):
            h = invert_premium(np.array([prem.price_local.at[i]], dtype=float), SCHEDULES[name])
            if is_round(h, tol=0.004)[0]:
                hammer[i], sched[i], source[i] = h[0], name, "inferred"
                break
    rest = prem.index[~done]
    if len(rest):  # tiny currencies: assume a flat 20% premium
        hammer[rest] = prem.loc[rest, "price_local"] / 1.20
        sched[rest], source[rest] = "flat 20%", "assumed"
    # snap to the round number when the recovered value is within tolerance
    snap = is_round(hammer.to_numpy(float)) & source.isin(["inferred", "inferred_weak"]).to_numpy()
    hv = hammer.to_numpy(float).copy()
    step = 10.0 ** (np.floor(np.log10(hv[snap])) - 1)
    hv[snap] = np.round(hv[snap] / step) * step
    return pd.DataFrame({"hammer": hv, "hammer_source": source,
                         "premium_schedule": sched, "schedule_round_share": share},
                        index=df.index)


def load_cpi(path):
    """Monthly US CPI from the Shiller S&P 500 dataset, plus market series."""
    m = pd.read_csv(path, parse_dates=["Date"])
    m = m.rename(columns={"Date": "month", "Consumer Price Index": "cpi", "SP500": "sp500",
                          "Long Interest Rate": "long_rate"})[["month", "cpi", "sp500", "long_rate"]]
    m["month"] = m.month.dt.to_period("M")
    return m.set_index("month")


def clean_transactions(tx_path, macro_path, base_month="2015-01"):
    raw = pd.read_csv(tx_path, low_memory=False, encoding_errors="replace")
    d = pd.DataFrame({
        "lot_id": raw["lot_num"],
        "case_id": raw["case_id"],
        "artist": raw["artist_name"].str.strip(),
        "title": raw["lot_title"].astype(str).str.strip(),
        "nationality": raw["nationality"].astype("string").str.strip(),
        "birth_year": _num(raw["Year of Birth"]),
        "work_year": raw["year_of_artwork"],
        "house": raw["auction_house"].str.replace("&amp;", "&", regex=False).str.strip(),
        "sale_name": raw["event name"].astype("string").str.strip(),
        "date": pd.to_datetime(raw["event date"], errors="coerce"),
        "lot_number": _num(raw["lot"].astype(str).str.extract(r"(\d+)")[0]),
        "price_local": _num(raw["bidding_currency"]),
        "price_usd": _num(raw["price_usd"]),
        "price_type": raw["Ham_Prem"],
        "ccy_price": raw["currency"],
        "est_low": _num(raw["estimate_min"]),
        "est_high": _num(raw["estimate_max"]),
        "est_ccy_code": raw["est_currency"],
        "material_code": raw["materials"].astype("Int64").astype("string"),
        "height": _num(raw["height"]), "width": _num(raw["width"]), "depth": _num(raw["depth"]),
        "has_provenance": raw["provenance"].notna(),
    })
    g = raw["genre"].astype(str).str.strip()
    d["genre"] = g.map(GENRE_CODES).fillna(g.str.lower().map(GENRE_NAMES)).fillna("Other")
    d["sold"] = d.price_usd.notna()
    d["month"] = d.date.dt.to_period("M")

    # --- sale currency: the price currency if sold, else inferred -------------
    code_map = (d[d.sold].groupby("est_ccy_code").ccy_price
                .agg(lambda s: s.value_counts().index[0]))
    d["sale_key"] = d.house + " | " + d.date.dt.strftime("%Y-%m-%d")
    sale_ccy = d[d.sold].groupby("sale_key").ccy_price.agg(lambda s: s.value_counts().index[0])
    house_ccy = d[d.sold].groupby("house").ccy_price.agg(lambda s: s.value_counts().index[0])
    d["ccy"] = (d.ccy_price
                .fillna(d.sale_key.map(sale_ccy))
                .fillna(d.est_ccy_code.where(d.est_ccy_code != 0).map(code_map))
                .fillna(d.house.map(house_ccy)))
    # code 0 doubles as "USD" and "not recorded": keep the estimate only if consistent
    est_ccy = d.est_ccy_code.map(code_map).where(d.est_ccy_code != 0, d.ccy)
    d["est_ccy_ok"] = est_ccy.eq(d.ccy)

    # --- exchange rate implied by the file's own sold lots ---------------------
    fx_obs = d[d.sold & (d.price_local > 0)].assign(fx=lambda x: x.price_usd / x.price_local)
    fx_m = fx_obs.groupby(["ccy", "month"]).fx.median().rename("fx_m")
    fx_y = fx_obs.groupby(["ccy", fx_obs.date.dt.year.rename("year")]).fx.median().rename("fx_y")
    d = d.join(fx_m, on=["ccy", "month"])
    d["year"] = d.date.dt.year
    d = d.join(fx_y, on=["ccy", "year"])
    d["usd_per_ccy"] = np.where(d.ccy.eq("USD"), 1.0, d.fx_m.fillna(d.fx_y))
    d = d.drop(columns=["fx_m", "fx_y"])

    # --- hammer price -----------------------------------------------------------
    d = d.join(recover_hammer(d))

    # --- constant dollars -------------------------------------------------------
    macro = load_cpi(macro_path)
    deflator = macro.cpi.loc[pd.Period(base_month, "M")] / macro.cpi
    d["deflator"] = d.month.map(deflator)
    for col in ("est_low", "est_high", "hammer"):
        d[col + "_usd_real"] = d[col] * d.usd_per_ccy * d.deflator

    d["hammer_to_low"] = d.hammer / d.est_low
    return d.sort_values(["date", "house", "lot_number", "lot_id"]).reset_index(drop=True), macro


def modelling_sample(d, min_house_lots=50, max_house_sold_share=0.97):
    """Lots a lender could have underwritten, with a known outcome.

    Keeps lots from October 2007 with a usable low estimate, at houses whose
    unsold lots are recorded in the file, and drops ratio outliers that are
    data errors rather than auction outcomes. Returns (sample, log of filters).
    """
    log = {"all lots": len(d)}
    s = d[d.date >= UNSOLD_RECORDED_FROM]
    log["from Oct 2007"] = len(s)
    s = s[s.est_low.gt(0) & s.est_ccy_ok & s.usd_per_ccy.notna()]
    log["with usable low estimate"] = len(s)
    hs = s.groupby("house").sold.agg(["size", "mean"])
    ok_houses = hs.index[(hs["size"] >= min_house_lots) & (hs["mean"] <= max_house_sold_share)]
    s = s[s.house.isin(ok_houses)]
    log["houses that record unsold lots"] = len(s)
    bad = s.sold & ~s.hammer_to_low.between(0.2, 30)
    s = s[~bad]
    log["after dropping ratio outliers"] = len(s)
    return s.reset_index(drop=True), log


def filter_notes(d, min_house_lots=50, max_house_sold_share=0.97, advance=0.50, selling_cost=0.10):
    """What the two outcome-based filters in modelling_sample remove, so the
    reader can judge them: the house filter, and sold lots whose hammer price
    is outside 0.2 to 30 times the low estimate. The low side matters to a
    lender (a sale at a tenth of the estimate is a large loss if it is real),
    so the note also gives the most the dropped low-side lots could add to
    the LGD of a 50% advance if every one of them were a genuine sale."""
    s = d[d.date >= UNSOLD_RECORDED_FROM]
    s = s[s.est_low.gt(0) & s.est_ccy_ok & s.usd_per_ccy.notna()]
    hs = s.groupby("house").sold.agg(["size", "mean"])
    big = hs["size"] >= min_house_lots
    s = s[s.house.isin(hs.index[big & (hs["mean"] <= max_house_sold_share)])]
    low = s[s.sold & (s.hammer_to_low < 0.2)]
    high = s[s.sold & (s.hammer_to_low > 30)]
    extra_loss = (low.est_low_usd_real * (advance - (1 - selling_cost) * low.hammer_to_low).clip(lower=0)).sum()
    return {"houses_before_filter": int(len(hs)), "houses_dropped_fewer_than_50_lots": int((~big).sum()),
            "houses_dropped_no_unsold_lots_recorded": int((big & (hs["mean"] > max_house_sold_share)).sum()),
            "outliers_below_0.2x_estimate": int(len(low)), "outliers_above_30x_estimate": int(len(high)),
            "value_share_of_low_outliers": float(low.est_low_usd_real.sum() / s.est_low_usd_real.sum()),
            "max_added_lgd_pp_at_50_if_low_outliers_were_real": float(100 * extra_loss / (advance * s.est_low_usd_real.sum()))}


# Published buyer's premium schedules for New York sales, the one period for
# which the dates of every change were checked against the houses' own
# announcements: Christie's raised its thresholds on 11 March 2013 and again
# on 30 September 2013, Sotheby's on 15 March 2013. (start date, schedule)
PUBLISHED_NY = {
    "Christie": [("2012-07-01", "25/50k-20/1M-12"), ("2013-03-11", "25/75k-20/1.5M-12"),
                 ("2013-09-30", "25/100k-20/2M-12")],
    "Sotheby": [("2012-07-01", "25/50k-20/1M-12"), ("2013-03-15", "25/100k-20/2M-12")],
}


def published_schedule_check(d, start="2012-07-01", end="2014-12-31"):
    """An outside check of recover_hammer: does the schedule inferred from
    round numbers equal the schedule the house had published for that day?
    The code is never told a date; it has to find the three changes of 2013."""
    x = d[d.sold & d.price_type.eq("Premium") & d.ccy.eq("USD") & d.date.between(start, end)].copy()
    x["h"] = x.house.str.extract("(Christie|Sotheby)")[0]
    x = x.dropna(subset=["h"])
    published = pd.Series(pd.NA, index=x.index, dtype="object")
    for house, steps in PUBLISHED_NY.items():
        for since, name in steps:
            published[(x.h == house) & (x.date >= pd.Timestamp(since))] = name
    agree = x.premium_schedule.eq(published)
    return {"period": f"{start} to {end}", "lots": int(len(x)), "share_with_published_schedule": float(agree.mean()),
            "by_house": {h: {"lots": int(m.sum()), "share": float(agree[m].mean())}
                         for h in PUBLISHED_NY for m in [x.h == h]}}
