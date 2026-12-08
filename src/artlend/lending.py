"""Lending arithmetic: what a lender loses if a loan against a work of art
defaults and the work is sent to auction.

Notation for one work
    E      low pre-sale estimate (the appraisal anchor); everything is per unit of E
    a      advance rate: loan = a * E
    c      selling cost (seller's commission and expenses) as a share of the price
    ratio  hammer price / E if the work sells
The lender recovers (1 - c) * ratio if the work sells. If it fails to sell,
the lender is left with a "burned" work whose value is not observed. We
assume that value is uniformly distributed between `lo` and `hi` times E
(see UnsoldValue), less the same selling cost, and work with the expected
loss, so results do not depend on random draws. EmpiricalUnsoldValue
replaces the assumed range with values observed when unsold works returned
to auction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnsoldValue:
    """Value of a work that failed to sell, as a share of its low estimate,
    before selling costs (the lender still has to sell it, so the selling
    cost is deducted from this value as well).

    Base case U[0.44, 0.70]: the upper end is the average reserve price, 70%
    of the low estimate (Ashenfelter and Graddy, 2011), i.e. the work would
    have sold just below its reserve; the lower end applies the 37% discount
    that failed works suffer at their next sale (Beggs and Graddy, 2008).
    """
    lo: float = 0.44
    hi: float = 0.70

    def scaled(self, selling_cost):
        return (1 - selling_cost) * self.lo, (1 - selling_cost) * self.hi

    def loss(self, a, selling_cost):
        """E[(a - net value)+] for a loan of a x low estimate."""
        lo, hi = self.scaled(selling_cost)
        if hi > lo:
            x = np.clip(a, lo, hi)
            return (x - lo) ** 2 / (2 * (hi - lo)) + np.maximum(a - hi, 0.0)
        return np.maximum(a - lo, 0.0)

    def prob(self, a, selling_cost):
        """P(net value < a)."""
        lo, hi = self.scaled(selling_cost)
        return np.clip((a - lo) / (hi - lo), 0, 1) if hi > lo else (a > lo + 1e-12).astype(float)

    def shocked(self, fall):
        """The same distribution after prices fall by `fall`."""
        return UnsoldValue(self.lo * (1 - fall), self.hi * (1 - fall))


class EmpiricalUnsoldValue:
    """Value of an unsold work drawn from observed values (shares of the low
    estimate, before selling costs), each equally likely. Used for the
    scenario built from unsold works that returned to auction (reoffer.py)."""

    def __init__(self, values):
        self.values = np.sort(np.asarray(values, dtype=float))

    def _apply(self, a, f):
        a = np.asarray(a, dtype=float)
        u, inv = np.unique(a, return_inverse=True)       # policies use few distinct rates
        return np.array([f(x) for x in u])[inv].reshape(a.shape)

    def loss(self, a, selling_cost):
        net = (1 - selling_cost) * self.values
        return self._apply(a, lambda x: np.maximum(x - net, 0.0).mean())

    def prob(self, a, selling_cost):
        net = (1 - selling_cost) * self.values
        return self._apply(a, lambda x: (net < x - 1e-12).mean())

    def shocked(self, fall):
        return EmpiricalUnsoldValue(self.values * (1 - fall))


BASE = UnsoldValue()
SCENARIOS = {
    "base U[0.44,0.70]": BASE,
    "optimistic 0.75 (Aubry et al.)": UnsoldValue(0.75, 0.75),
    "at reserve 0.70": UnsoldValue(0.70, 0.70),
    "pessimistic 0.44": UnsoldValue(0.44, 0.44),
}


def expected_loss(a, sold, ratio, selling_cost=0.10, unsold=BASE):
    """Expected loss per unit of low estimate when lending `a` against each lot.

    a      : advance rate(s); scalar, per-lot array (n,), or menu (k,) to get (n, k)
    sold   : (n,) bool
    ratio  : (n,) hammer / low estimate (ignored where not sold)
    """
    sold = np.asarray(sold, dtype=bool)
    ratio = np.where(sold, np.asarray(ratio, dtype=float), 0.0)
    a = np.asarray(a, dtype=float)
    if a.ndim == 1 and a.shape[0] != sold.shape[0]:      # a menu of rates
        a, sold, ratio = a[None, :], sold[:, None], ratio[:, None]
    loss_sold = np.maximum(a - (1 - selling_cost) * ratio, 0.0)
    return np.where(sold, loss_sold, unsold.loss(a, selling_cost))


def shortfall_prob(a, sold, ratio, selling_cost=0.10, unsold=BASE):
    """Probability that liquidation proceeds fall short of the loan.
    Inputs broadcast like numpy arrays (use a[None, :] with sold[:, None] for a menu)."""
    sold = np.asarray(sold, dtype=bool)
    ratio = np.where(sold, np.asarray(ratio, dtype=float), 0.0)
    a = np.asarray(a, dtype=float)
    return np.where(sold, (a > (1 - selling_cost) * ratio + 1e-12).astype(float), unsold.prob(a, selling_cost))


def book_metrics(a, est, sold, ratio, selling_cost=0.10, unsold=BASE):
    """Portfolio metrics for a book of loans, every loan liquidated.

    lgd is the loss given default of the book: expected dollars lost per
    dollar lent if the loans default and the collateral goes to auction.
    """
    a = np.broadcast_to(np.asarray(a, dtype=float), np.shape(est))
    est = np.asarray(est, dtype=float)
    loss = expected_loss(a, sold, ratio, selling_cost, unsold) * est
    loan = a * est
    sf = shortfall_prob(a, sold, ratio, selling_cost, unsold)
    return {
        "n_loans": int(len(est)),
        "credit_share": float(loan.sum() / est.sum()),     # dollars lent per dollar of low estimate
        "mean_advance": float(a.mean()),
        "lgd": float(loss.sum() / loan.sum()),
        "shortfall_rate": float(sf.mean()),
        "worst_5pct_loss": float(np.sort(loss / loan)[-max(1, len(est) // 20):].mean()),
    }


def flat_rate_for_budget(budget, est, sold, ratio, selling_cost=0.10, unsold=BASE,
                         grid=np.round(np.arange(0.20, 0.901, 0.01), 2)):
    """Highest single advance rate whose book LGD stays within `budget`."""
    est = np.asarray(est, dtype=float)
    loss = expected_loss(grid, sold, ratio, selling_cost, unsold) * est[:, None]
    lgd = loss.sum(0) / (grid * est.sum())
    ok = np.flatnonzero(lgd <= budget)
    return float(grid[ok[-1]]) if len(ok) else float(grid[0])


def two_tier_rates_for_budget(budget, big, est, sold, ratio, selling_cost=0.10, unsold=BASE,
                              grid=np.round(np.arange(0.20, 0.901, 0.01), 2)):
    """A rule of thumb a credit officer could write down: one advance rate
    for ordinary works and one for expensive works (`big`). Returns the pair
    (rate for ordinary, rate for expensive) that extends the most credit
    while the book LGD stays within `budget`."""
    est, big = np.asarray(est, dtype=float), np.asarray(big, dtype=bool)
    loss = expected_loss(grid, sold, ratio, selling_cost, unsold) * est[:, None]
    loss_s, loss_b = loss[~big].sum(0), loss[big].sum(0)
    loan = grid[:, None] * est[~big].sum() + grid[None, :] * est[big].sum()
    ok = loss_s[:, None] + loss_b[None, :] <= budget * loan
    if not ok.any():
        return float(grid[0]), float(grid[0])
    i, j = np.unravel_index(np.argmax(np.where(ok, loan, -np.inf)), loan.shape)
    return float(grid[i]), float(grid[j] if big.any() else grid[i])


def advance_from_curve(pred, grid, threshold):
    """Risk-based advance: for each lot, the highest advance rate on `grid`
    whose predicted shortfall probability is at most `threshold`.

    Why a common shortfall probability: lending one more dollar against a
    work loses that dollar exactly when proceeds fall short, so the marginal
    expected loss equals the shortfall probability. Credit is maximized for a
    given loss budget when that marginal loss is equal across loans.

    pred : (n, k) predicted shortfall probability at each grid rate,
           non-decreasing along the grid."""
    ok = pred <= threshold
    last = pred.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
    return np.where(ok.any(axis=1), grid[last], grid[0])


def calibrate_threshold(budget, pred, grid, est, sold, ratio, selling_cost=0.10,
                        unsold=BASE, n_steps=400):
    """Largest threshold for which the policy's realized LGD on held-out
    calibration loans stays within `budget`. The model is used only to rank
    lots; the level of risk taken is set by realized outcomes."""
    cand = np.unique(np.quantile(pred, np.linspace(0, 1, n_steps)))
    best = cand[0]
    for lam in cand:
        a = advance_from_curve(pred, grid, lam)
        if book_metrics(a, est, sold, ratio, selling_cost, unsold)["lgd"] <= budget:
            best = lam
        else:
            break
    return float(best)


def flat_frontier(est, sold, ratio, selling_cost=0.10, unsold=BASE,
                  grid=np.round(np.arange(0.30, 0.801, 0.01), 2)):
    """(advance rate, LGD) for every flat rule on the grid: the benchmark frontier."""
    est = np.asarray(est, dtype=float)
    loss = expected_loss(grid, sold, ratio, selling_cost, unsold) * est[:, None]
    return grid, loss.sum(0) / (grid * est.sum())


def gain_over_flat(a, est, sold, ratio, selling_cost=0.10, unsold=BASE):
    """Compare a policy with the flat rules on the same loans.

    Returns the policy's credit share and LGD, the extra credit it extends
    over the flat rule with the same LGD, and its LGD relative to the flat
    rule that lends the same volume."""
    m = book_metrics(a, est, sold, ratio, selling_cost, unsold)
    g, lgd = flat_frontier(est, sold, ratio, selling_cost, unsold)
    flat_credit_same_lgd = float(np.interp(m["lgd"], lgd, g))
    flat_lgd_same_credit = float(np.interp(m["credit_share"], g, lgd))
    return {"credit_share": m["credit_share"], "lgd": m["lgd"],
            "extra_credit_pp": 100 * (m["credit_share"] - flat_credit_same_lgd),
            "lgd_vs_flat": m["lgd"] / flat_lgd_same_credit - 1}
