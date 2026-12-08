"""What is an unsold work worth? Evidence from works that came back.

The lending arithmetic needs the value of a work that failed to sell, which
nobody observes on the day. Some of those works return to auction later, and
then the file shows what happened: the new estimate, whether the work sold
and at what price. This module finds those works and turns their outcomes
into an observed distribution of value, as a share of the low estimate at
the failed sale.

A work is recognized by artist, title, year, height, width, medium and
material. Only paintings and works on paper with a specific title are used:
prints, photographs and sculpture exist in editions, so an identical
description can be a different object, and "Untitled" identifies nothing.

Limits, stated in the manuscript: owners choose which works to re-offer, the
return is a year later on average and not a forced sale, and a work that
fails twice is still not observed, so its value is assumed again.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lending import BASE, EmpiricalUnsoldValue

UNIQUE_MEDIA = ("Painting", "Work on paper")
GENERIC_TITLE = r"(untitled|sans titre|ohne titel|senza titolo|sin titulo|composition|komposition)?( ?\d*)?"
MIN_GAP_DAYS = 30


def work_key(table):
    """Identifier of a physical work, or NA where the description is too thin."""
    title = table.title.astype("string").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    usable = (table.genre.isin(UNIQUE_MEDIA) & title.notna() & (title.str.len() >= 4)
              & ~title.str.fullmatch(GENERIC_TITLE).fillna(True)
              & table.work_year.notna() & table.height.gt(0) & table.width.gt(0))
    key = (table.artist.astype(str) + "|" + title.astype(str) + "|" + table.work_year.fillna(0).astype(int).astype(str)
           + "|" + table.height.round(1).astype(str) + "|" + table.width.round(1).astype(str)
           + "|" + table.genre.astype(str) + "|" + table.material_code.astype(str))
    return key.where(usable)


def reoffered_unsold(table):
    """One row per unsold lot whose work is offered again at least 30 days
    later, with the outcome of that next offer.

    est_ratio     new low estimate / low estimate at the failed sale
    resale_ratio  hammer price at the next offer / low estimate at the failed sale (NaN if it failed again)
    """
    x = table.assign(key=work_key(table)).dropna(subset=["key"]).sort_values(["date", "lot_id"])
    g = x.groupby("key")
    nxt = pd.DataFrame({"next_date": g.date.shift(-1), "next_sold": g.sold.shift(-1),
                        "next_est": g.est_low_usd_real.shift(-1), "next_hammer": g.hammer_usd_real.shift(-1),
                        "next_house": g.house.shift(-1)})
    x = pd.concat([x, nxt], axis=1)
    r = x[~x.sold & x.next_date.notna()].copy()
    r["gap_years"] = (r.next_date - r.date).dt.days / 365.25
    r = r[r.gap_years * 365.25 >= MIN_GAP_DAYS]
    r["next_sold"] = r.next_sold.astype(bool)
    r["est_ratio"] = r.next_est / r.est_low_usd_real
    r["resale_ratio"] = (r.next_hammer / r.est_low_usd_real).where(r.next_sold)
    cols = ["lot_id", "artist", "title", "genre", "house", "date", "est_low_usd_real", "next_date", "next_house",
            "gap_years", "next_sold", "est_ratio", "resale_ratio"]
    return r[cols].reset_index(drop=True), int((~x.sold).sum())


def observed_values(r, failed_again="base"):
    """Value of each re-offered work as a share of its original low estimate.

    Sold at the next offer: the hammer price. Failed again: still unobserved,
    so the base assumption (midpoint of 44% to 70%) is applied to the new,
    lower estimate. failed_again="drop" keeps only the works that sold.
    """
    sold = r.resale_ratio[r.next_sold].to_numpy(float)
    if failed_again == "drop":
        return sold
    again = 0.5 * (BASE.lo + BASE.hi) * r.est_ratio[~r.next_sold].to_numpy(float)
    return np.r_[sold, again]


def scenarios(table):
    """The two unsold-value scenarios built from re-offered works."""
    r, _ = reoffered_unsold(table)
    return {"resale, works that sold": EmpiricalUnsoldValue(observed_values(r, "drop")),
            "resale, all returned works": EmpiricalUnsoldValue(observed_values(r, "base"))}


def summary(table):
    r, n_unsold = reoffered_unsold(table)
    s = r.resale_ratio.dropna()
    q = lambda x, p: float(np.quantile(x, p))
    v = observed_values(r, "base")
    return {"unsold_identifiable": n_unsold, "returned": int(len(r)), "share_returned": float(len(r) / n_unsold),
            "median_gap_years": float(r.gap_years.median()), "share_same_house": float((r.house == r.next_house).mean()),
            "new_estimate_vs_old_median": float(r.est_ratio.median()),
            "share_sold_on_return": float(r.next_sold.mean()), "sold_on_return": int(r.next_sold.sum()),
            "resale_vs_old_estimate": {"p05": q(s, .05), "p25": q(s, .25), "median": q(s, .5), "p75": q(s, .75), "mean": float(s.mean())},
            "share_resold_below_44pct": float((s < BASE.lo).mean()), "share_resold_above_70pct": float((s > BASE.hi).mean()),
            "value_all_returned": {"p05": q(v, .05), "p25": q(v, .25), "median": q(v, .5), "p75": q(v, .75), "mean": float(v.mean())}}
