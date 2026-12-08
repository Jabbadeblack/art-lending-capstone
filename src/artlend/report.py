"""Tables and figures for the manuscript. Every number in the paper is
produced here from the saved walk-forward output."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import BUDGETS, GRID, POLICIES
from .lending import BASE, book_metrics, expected_loss, flat_frontier, gain_over_flat

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e6e6e6"
COLORS = {"flat": "#666666", "gbm": "#257de0", "est_only": "#f47230", "linear": "#00b894", "two_tier": "#9b59b6"}
LABELS = {"flat": "Flat rule", "gbm": "Gradient boosting, all features",
          "est_only": "Gradient boosting, estimate only", "linear": "Logistic regression, all features",
          "two_tier": "Two-tier flat rule (below and above $250,000)"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDLINE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def outcomes(advances, table, extra=()):
    cols = ["lot_id", "est_low_usd_real", "o_sold", "o_log_ratio_sold", "date", *extra]
    d = advances.merge(table[cols], on="lot_id")
    d["ratio"] = np.exp(d.o_log_ratio_sold)
    return d


def _arr(d):
    return d.est_low_usd_real.to_numpy(), d.o_sold.to_numpy(), d.ratio.to_numpy()


def main_table(d, budgets=BUDGETS, policies=POLICIES, selling_cost=0.10, unsold=BASE):
    """Out-of-sample book metrics of every policy at every loss budget."""
    est, sold, ratio = _arr(d)
    rows = []
    for b in budgets:
        for p in policies:
            a = d[f"{p}_{b:g}"].to_numpy()
            m = book_metrics(a, est, sold, ratio, selling_cost, unsold)
            g = gain_over_flat(a, est, sold, ratio, selling_cost, unsold)
            rows.append({"budget": b, "policy": p, "lgd": m["lgd"], "credit_share": m["credit_share"],
                         "mean_advance": m["mean_advance"], "shortfall_rate": m["shortfall_rate"],
                         "worst_5pct_loss": m["worst_5pct_loss"],
                         "extra_credit_pp": g["extra_credit_pp"], "lgd_vs_flat": g["lgd_vs_flat"]})
    return pd.DataFrame(rows)


def fixed_rule(d, a=0.50, selling_cost=0.10, unsold=BASE):
    est, sold, ratio = _arr(d)
    return book_metrics(a, est, sold, ratio, selling_cost, unsold)


def bootstrap_gain(d, policy="gbm", budget=0.01, n_boot=1000, seed=0, selling_cost=0.10, unsold=BASE):
    """Confidence interval for the gain over the flat rule, resampling whole
    auction days (lots in the same sale share a market and a saleroom).

    Every quantity involved is a sum over loans, so the sums are taken once
    per auction day and the bootstrap resamples days."""
    rng = np.random.default_rng(seed)
    est, sold, ratio = _arr(d)
    a = d[f"{policy}_{budget:g}"].to_numpy()
    grid = np.round(np.arange(0.30, 0.801, 0.01), 2)
    cols = np.column_stack([a * est, expected_loss(a, sold, ratio, selling_cost, unsold) * est, est,
                            expected_loss(grid, sold, ratio, selling_cost, unsold) * est[:, None]])
    day = pd.factorize(d.date)[0]
    daily = np.zeros((day.max() + 1, cols.shape[1]))
    np.add.at(daily, day, cols)

    def gain(tot):
        loan, loss, value, flat_loss = tot[0], tot[1], tot[2], tot[3:]
        credit, lgd = loan / value, loss / loan
        flat_lgd = flat_loss / (grid * value)
        return (100 * (credit - np.interp(lgd, flat_lgd, grid)), lgd / np.interp(credit, grid, flat_lgd) - 1)

    point = gain(daily.sum(0))
    n = len(daily)
    out = np.array([gain(daily[rng.integers(0, n, n)].sum(0)) for _ in range(n_boot)])
    q = lambda x: np.quantile(x, [0.025, 0.975])
    return {"extra_credit_pp": float(point[0]), "extra_credit_ci": q(out[:, 0]),
            "lgd_vs_flat": float(point[1]), "lgd_vs_flat_ci": q(out[:, 1]),
            "share_positive": float((out[:, 0] > 0).mean()), "auction_days": int(n)}


def paired_gain(d, policy="gbm", other="est_only", budget=0.01, n_boot=1000, seed=0, selling_cost=0.10, unsold=BASE):
    """Is `policy` better than `other`? Difference in extra credit at equal
    LGD, with a confidence interval from the same resampled auction days for
    both policies (a paired comparison: what the two policies share cancels)."""
    rng = np.random.default_rng(seed)
    est, sold, ratio = _arr(d)
    grid = np.round(np.arange(0.30, 0.801, 0.01), 2)
    day = pd.factorize(d.date)[0]

    def by_day(cols):
        out = np.zeros((day.max() + 1, cols.shape[1]))
        np.add.at(out, day, cols)
        return out

    base = by_day(np.column_stack([est, expected_loss(grid, sold, ratio, selling_cost, unsold) * est[:, None]]))
    pol = {}
    for p in (policy, other):
        a = d[f"{p}_{budget:g}"].to_numpy()
        pol[p] = by_day(np.column_stack([a * est, expected_loss(a, sold, ratio, selling_cost, unsold) * est]))

    def gain(tot, tot_base):
        value, flat_lgd = tot_base[0], tot_base[1:] / (grid * tot_base[0])
        return 100 * (tot[0] / value - np.interp(tot[1] / tot[0], flat_lgd, grid))

    point = gain(pol[policy].sum(0), base.sum(0)) - gain(pol[other].sum(0), base.sum(0))
    n = len(base)
    draws = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        tb = base[i].sum(0)
        draws[k] = gain(pol[policy][i].sum(0), tb) - gain(pol[other][i].sum(0), tb)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"difference_pp": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "share_positive": float((draws > 0).mean())}


def loss_sources(d, budget=0.01, selling_cost=0.10, unsold=BASE):
    """Where the loss comes from: lots that sold (observed prices) or lots
    that failed to sell (assumed value)."""
    est, sold, ratio = _arr(d)
    out = {}
    for name, a in (("fixed_50", np.full(len(d), 0.5)), ("gbm", d[f"gbm_{budget:g}"].to_numpy())):
        loss = expected_loss(a, sold, ratio, selling_cost, unsold) * est
        out[name] = {"lgd": float(loss.sum() / (a * est).sum()),
                     "lgd_from_sold_lots": float(loss[sold].sum() / (a * est).sum()),
                     "share_of_loss_from_unsold_lots": float(loss[~sold].sum() / loss.sum())}
    out["unsold_share_of_lots"] = float((~sold).mean())
    out["unsold_share_of_value"] = float(est[~sold].sum() / est.sum())
    return out


def concentration(d, budget=0.01, big=1e6, selling_cost=0.10, unsold=BASE):
    """How much of the result rests on the most valuable works."""
    est, sold, ratio = _arr(d)
    a = d[f"gbm_{budget:g}"].to_numpy()
    loss = np.sort(expected_loss(a, sold, ratio, selling_cost, unsold) * est)[::-1]
    small = d[d.est_low_usd_real < big]
    e2, s2, r2_ = _arr(small)
    g = gain_over_flat(small[f"gbm_{budget:g}"].to_numpy(), e2, s2, r2_, selling_cost, unsold)
    return {"lots_above_1m": int((est >= big).sum()), "value_share_above_1m": float(est[est >= big].sum() / est.sum()),
            "extra_credit_pp_without_lots_above_1m": g["extra_credit_pp"],
            "share_of_model_loss_top_1pct_of_loans": float(loss[: len(loss) // 100].sum() / loss.sum()),
            "share_of_model_loss_top_10_loans": float(loss[:10].sum() / loss.sum())}


def by_period(d, budget=0.01, selling_cost=0.10, unsold=BASE):
    rows = []
    for per, g in d.groupby("period"):
        est, sold, ratio = _arr(g)
        row = {"period": per, "n": len(g), "unsold_share": 1 - sold.mean(),
               "fixed_50_lgd": book_metrics(0.5, est, sold, ratio, selling_cost, unsold)["lgd"]}
        for p in ("flat", "gbm"):
            m = book_metrics(g[f"{p}_{budget:g}"].to_numpy(), est, sold, ratio, selling_cost, unsold)
            row[f"{p}_lgd"], row[f"{p}_credit"] = m["lgd"], m["credit_share"]
        for p in ("gbm", "est_only"):      # extra credit over the flat rule with the same LGD, within the half-year
            if f"{p}_{budget:g}" in g:
                row[f"{p}_extra_credit_pp"] = gain_over_flat(g[f"{p}_{budget:g}"].to_numpy(), est, sold, ratio,
                                                             selling_cost, unsold)["extra_credit_pp"]
        rows.append(row)
    return pd.DataFrame(rows)


def by_group(d, col, budget=0.01, selling_cost=0.10, unsold=BASE):
    rows = []
    for key, g in d.groupby(col, observed=True):
        est, sold, ratio = _arr(g)
        gain = gain_over_flat(g[f"gbm_{budget:g}"].to_numpy(), est, sold, ratio, selling_cost, unsold)
        rows.append({"group": key, "n": len(g), "unsold_share": 1 - sold.mean(),
                     "fixed_50_lgd": book_metrics(0.5, est, sold, ratio, selling_cost, unsold)["lgd"], **gain})
    return pd.DataFrame(rows)


def risk_deciles(d, budget=0.01, selling_cost=0.10, unsold=BASE):
    """Sort test lots by the model's predicted shortfall probability at a 50%
    advance and report what happened in each tenth."""
    est, sold, ratio = _arr(d)
    dec = pd.qcut(d.gbm_pred_shortfall_50.rank(method="first"), 10, labels=False) + 1
    loss50 = expected_loss(0.5, sold, ratio, selling_cost, unsold)
    t = pd.DataFrame({"decile": dec, "unsold": ~sold, "loss": loss50 * est, "loan": 0.5 * est,
                      "loss_per_dollar": loss50 / 0.5, "advance": d[f"gbm_{budget:g}"],
                      "predicted": d.gbm_pred_shortfall_50})
    g = t.groupby("decile")
    return pd.DataFrame({"n": g.size(), "predicted_shortfall_at_50": g.predicted.mean(),
                         "unsold_share": g.unsold.mean(),
                         "lgd_at_50_equal_weight": g.loss_per_dollar.mean(),
                         "lgd_at_50_dollar_weight": g.loss.sum() / g.loan.sum(),
                         "model_advance": g.advance.mean()}).reset_index()


def stale_appraisal(d, shocks=(0.0, 0.10, 0.20, 0.30), budget=0.01, selling_cost=0.10, unsold=BASE):
    """LGD if prices fall by `shock` between appraisal and liquidation."""
    est, sold, ratio = _arr(d)
    rows = []
    for s in shocks:
        u = unsold.shocked(s)
        row = {"price_fall": s, "fixed_50": book_metrics(0.5, est, sold, ratio * (1 - s), selling_cost, u)["lgd"]}
        for p in ("flat", "gbm"):
            row[p] = book_metrics(d[f"{p}_{budget:g}"].to_numpy(), est, sold, ratio * (1 - s), selling_cost, u)["lgd"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_frontier(d, main, ci, path, selling_cost=0.10, unsold=BASE):
    """Left: credit extended against loss given default, out of sample.
    Right: the model's extra credit over the flat rule with the same loss."""
    est, sold, ratio = _arr(d)
    g, lgd = flat_frontier(est, sold, ratio, selling_cost, unsold)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    keep = (lgd <= 0.045) & (g >= 0.40)
    ax.plot(100 * lgd[keep], 100 * g[keep], color=COLORS["flat"], lw=2, label="Flat rules (one rate for every work)")
    for p in ("linear", "est_only", "gbm"):
        m = main[main.policy == p]
        ax.plot(100 * m.lgd, 100 * m.credit_share, color=COLORS[p], lw=1.2 if p == "linear" else 2, marker="o",
                ms=4 if p == "linear" else 5, markeredgecolor="white", markeredgewidth=1, label=LABELS[p])
    f50 = book_metrics(0.5, est, sold, ratio, selling_cost, unsold)["lgd"]
    ax.scatter([100 * f50], [50], s=46, color="white", edgecolor=COLORS["flat"], linewidth=2, zorder=5)
    ax.annotate("Industry rule:\n50% advance", (100 * f50, 50), xytext=(0.12, 55.5),
                color=MUTED, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=5))
    ax.set_xlabel("Loss given default of the loan book (% of amount lent)")
    ax.set_ylabel("Credit extended (% of low-estimate value)")
    ax.set_title("Lending frontier, out of sample")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_xlim(0, 4.3)

    ax = axes[1]
    ax.axhline(0, color=MUTED, lw=0.8)
    for p, shift in (("est_only", -0.16), ("gbm", 0.16)):
        m = main[main.policy == p]
        lo = np.array([ci[f"{p}_{b:g}"]["extra_credit_ci"][0] for b in m.budget])
        hi = np.array([ci[f"{p}_{b:g}"]["extra_credit_ci"][1] for b in m.budget])
        x = np.arange(len(m)) + shift
        ax.vlines(x, lo, hi, color=COLORS[p], lw=2)
        ax.scatter(x, m.extra_credit_pp, s=36, color=COLORS[p], edgecolor="white", linewidth=1.5, zorder=5,
                   label="All features" if p == "gbm" else "Estimate only")
        if p == "gbm":
            for xi, v, top in zip(x, m.extra_credit_pp, hi):
                ax.annotate(f"{v:+.1f}", (xi, top), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5)
    x = np.arange(len(m))
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.86))
    ax.set_ylim(top=ax.get_ylim()[1] + 0.25)
    ax.set_xticks(x); ax.set_xticklabels([f"{100 * b:g}%" for b in m.budget])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Loss budget the policy is calibrated to")
    ax.set_ylabel("Percentage points of low-estimate value")
    ax.set_title("Extra credit vs flat rule at equal loss")
    ax.annotate("Dots: gain. Lines: 95% bootstrap intervals,\nresampling auction days", (0.03, 0.97), xycoords="axes fraction",
                va="top", color=MUTED, fontsize=8.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_deciles(dec, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    x = dec.decile
    axes[0].bar(x, 100 * dec.unsold_share, color=COLORS["gbm"], width=0.7)
    axes[0].set_title("Share of works that failed to sell")
    axes[0].set_ylabel("% of lots")
    axes[1].bar(x, 100 * dec.lgd_at_50_equal_weight, color=COLORS["gbm"], width=0.7)
    axes[1].set_title("Loss given default under a flat 50% advance")
    axes[1].set_ylabel("% of amount lent")
    for ax, col in zip(axes, ("unsold_share", "lgd_at_50_equal_weight")):
        ax.set_xticks(x); ax.grid(axis="x", visible=False)
        ax.set_xlabel("Decile of model-predicted risk (1 = safest, 10 = riskiest)")
        for i in (0, 9):
            ax.annotate(f"{100 * dec[col].iloc[i]:.1f}%", (x.iloc[i], 100 * dec[col].iloc[i]),
                        ha="center", va="bottom", fontsize=8.5, xytext=(0, 2), textcoords="offset points")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_periods(per, budget, path):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(per))
    ax.axhline(100 * budget, color=MUTED, lw=0.9, ls=(0, (4, 3)), label=f"Loss budget ({100 * budget:g}%)")
    ax.plot(x, 100 * per.fixed_50_lgd, color=COLORS["linear"], lw=2, marker="o", ms=5, markeredgecolor="white", label="Fixed 50% advance, never recalibrated")
    ax.plot(x, 100 * per.flat_lgd, color=COLORS["flat"], lw=2, marker="o", ms=5, markeredgecolor="white", label="Flat rule, recalibrated each half-year")
    ax.plot(x, 100 * per.gbm_lgd, color=COLORS["gbm"], lw=2, marker="o", ms=5, markeredgecolor="white", label="Model, recalibrated each half-year")
    ax.set_xticks(x); ax.set_xticklabels(per.period, rotation=45, ha="right")
    ax.set_ylabel("Realised loss given default (% of amount lent)")
    ax.set_title("Realised loss in each test half-year")
    ax.set_ylim(0, None); ax.legend(fontsize=8.5, loc="lower left", ncol=2)
    fig.savefig(path); plt.close(fig)


def fig_recording(rec, path):
    """Why the raw file cannot be used as is: what it records changes in 2007."""
    rec = rec[rec.year.between(2000, 2014)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharex=True)
    axes[0].plot(rec.year, 100 * rec.share_sold, color=COLORS["gbm"], lw=2, marker="o", ms=5, markeredgecolor="white")
    axes[0].set_title("Lots recorded as sold"); axes[0].set_ylabel("% of lots in the file"); axes[0].set_ylim(0, 105)
    axes[0].annotate("Unsold lots are recorded\nonly from autumn 2007", (2008, 100 * rec.share_sold[rec.year == 2008].iloc[0]),
                     xytext=(2000.3, 38), color=MUTED, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    axes[1].plot(rec.year, 100 * rec.share_premium_incl, color=COLORS["est_only"], lw=2, marker="o", ms=5, markeredgecolor="white")
    axes[1].set_title("Prices that include the buyer's premium"); axes[1].set_ylabel("% of sold lots"); axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.set_xticks(range(2000, 2015, 2))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_importance(imp, path, top=12):
    imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(imp.label, imp.mean_abs_shap, color=COLORS["gbm"], height=0.65)
    ax.grid(axis="y", visible=False)
    for y, (v, s) in enumerate(zip(imp.mean_abs_shap, imp.direction)):
        ax.annotate(s, (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)
    ax.set_xlabel("Mean absolute contribution to predicted shortfall risk (log-odds)")
    ax.set_title("What drives collateral risk at a 50% advance")
    ax.set_xlim(0, imp.mean_abs_shap.max() * 1.45)
    fig.savefig(path); plt.close(fig)


def fig_reoffer(r, path, unsold=BASE):
    """What unsold works fetched when they came back to auction, against the
    range the base case assumes."""
    s = r.resale_ratio.dropna()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bins = np.arange(0, 2.01, 0.1)
    ax.axvspan(100 * unsold.lo, 100 * unsold.hi, color=COLORS["est_only"], alpha=0.16, lw=0)
    ax.hist(100 * s.clip(upper=1.999), bins=100 * bins, color=COLORS["gbm"], edgecolor="white", linewidth=0.8)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    ax.annotate("Range assumed\nin the base case", (100 * (unsold.lo + unsold.hi) / 2, top * 1.20), ha="center", va="top",
                color="#b3541e", fontsize=8.5)
    ax.axvline(100 * s.median(), ymax=0.84, color=INK, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"Median {100 * s.median():.0f}%", (100 * s.median(), top * 0.70), xytext=(6, 0), textcoords="offset points",
                fontsize=8.5, color=INK)
    ax.annotate(f"{len(r):,} unsold works returned to auction.\n{r.next_sold.mean():.0%} sold (shown here); "
                f"{1 - r.next_sold.mean():.0%} failed again.", (0.99, 0.80), xycoords="axes fraction", ha="right", va="top",
                color=MUTED, fontsize=8.5)
    ax.set_xlabel("Hammer price at the next auction (% of the low estimate at the failed sale)")
    ax.set_ylabel("Works")
    ax.set_title("What an unsold work fetched when it came back")
    ax.set_xticks(range(0, 201, 25)); ax.set_xticklabels([f"{v}" if v < 200 else "200+" for v in range(0, 201, 25)])
    ax.grid(axis="x", visible=False)
    fig.savefig(path); plt.close(fig)
