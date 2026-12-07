"""A small advance-rate calculator for the defense: pick a work from the
test period and see what the model would have lent against it, why, and
what happened when the work went to auction."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import MENU
from .lending import BASE, expected_loss
from .report import COLORS, INK, MUTED

SERIES = ["#257de0", "#f47230", "#00b894"]


def lots(advances, table, budget=0.01):
    cols = ["lot_id", "artist", "title", "genre", "house", "date", "est_low_usd_real", "o_sold", "hammer_to_low"]
    d = advances.merge(table[cols], on="lot_id")
    d["model_advance"] = d[f"gbm_{budget:g}"]
    d["flat_advance"] = d[f"flat_{budget:g}"]
    return d


def quote(d, lot_id, selling_cost=0.10, unsold=BASE):
    """One loan decision, in words."""
    r = d[d.lot_id == lot_id].iloc[0]
    est = r.est_low_usd_real
    out = {"artist": r.artist, "title": r.title, "medium": r.genre, "house": r.house, "sale date": str(r.date.date()),
           "low estimate (2015 USD)": round(est), "model advance rate": float(r.model_advance),
           "flat-rule advance rate": float(r.flat_advance),
           "model loan (USD)": round(r.model_advance * est), "flat-rule loan (USD)": round(r.flat_advance * est),
           "predicted shortfall probability at 50%": round(float(r.gbm_p_50), 3),
           "outcome": f"sold at {r.hammer_to_low:.2f} x low estimate" if r.o_sold else "failed to sell"}
    for name, a in (("model", r.model_advance), ("flat rule", r.flat_advance)):
        loss = expected_loss(a, [r.o_sold], [r.hammer_to_low if r.o_sold else np.nan], selling_cost, unsold)[0]
        out[f"loss on the {name} loan (USD, expected if unsold)"] = round(loss * est)
    return pd.Series(out)


def examples(d, period=None, seed=0):
    """Three works with similar estimates and very different predicted risk."""
    x = d if period is None else d[d.period == period]
    x = x[x.est_low_usd_real.between(20_000, 200_000)]
    q = x.gbm_p_50.rank(pct=True)
    rng = np.random.default_rng(seed)
    pick = lambda lo, hi: int(rng.choice(x.lot_id[(q >= lo) & (q <= hi)].to_numpy()))
    return [pick(0.02, 0.08), pick(0.47, 0.53), pick(0.92, 0.98)]


def fig_curves(d, lot_ids, budget=0.01, threshold=None, path=None):
    """Predicted shortfall curves: the model lends up to the point where each
    curve crosses the common threshold."""
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    cols = [f"gbm_p_{round(100 * a):d}" for a in MENU]
    for color, lot_id in zip(SERIES, lot_ids):
        r = d[d.lot_id == lot_id].iloc[0]
        label = f"{r.artist}, {r.genre.lower()}: lend {100 * r.model_advance:.0f}%"
        ax.plot(100 * MENU, 100 * r[cols].to_numpy(dtype=float), color=color, lw=2, label=label)
        ax.scatter([100 * r.model_advance], [100 * np.interp(r.model_advance, MENU, r[cols].to_numpy(dtype=float))],
                   s=40, color=color, edgecolor="white", linewidth=1.5, zorder=5)
    if threshold is not None:
        ax.axhline(100 * threshold, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.annotate("Common risk threshold", (31, 100 * threshold), va="bottom", color=MUTED, fontsize=8.5)
    ax.set_xlabel("Advance rate (% of low estimate)")
    ax.set_ylabel("Predicted probability of a shortfall (%)")
    ax.set_title("Same rule, different loans: lend until the risk reaches the threshold")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.92))
    if path:
        fig.savefig(path)
    return fig
