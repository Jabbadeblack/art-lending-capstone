import numpy as np
from artlend.lending import (UnsoldValue, expected_loss, shortfall_prob, book_metrics,
                             flat_rate_for_budget, advance_from_curve, calibrate_threshold)
from artlend.splits import walk_forward
from artlend.data import invert_premium, is_round, SCHEDULES


def test_sold_lot_loss_is_break_even_at_net_proceeds():
    # hammer = 0.8 x low estimate, 10% selling cost -> lender nets 0.72
    assert expected_loss(0.72, [True], [0.8])[0] < 1e-12
    assert abs(expected_loss(0.80, [True], [0.8])[0] - 0.08) < 1e-12


def test_unsold_expected_loss_matches_simulation():
    u = UnsoldValue(0.44, 0.70)
    rng = np.random.default_rng(0)
    draws = 0.9 * rng.uniform(0.44, 0.70, 400_000)
    for a in (0.35, 0.50, 0.60, 0.75):
        sim = np.maximum(a - draws, 0).mean()
        assert abs(expected_loss(a, [False], [np.nan], 0.10, u)[0] - sim) < 5e-4
        assert abs(shortfall_prob(a, [False], [np.nan], 0.10, u)[0] - (draws < a).mean()) < 5e-3


def test_menu_shape_and_monotone():
    menu = np.array([0.3, 0.5, 0.7])
    L = expected_loss(menu, [True, False], [1.2, np.nan])
    assert L.shape == (2, 3) and (np.diff(L, axis=1) >= 0).all()


def test_flat_rate_respects_budget():
    rng = np.random.default_rng(1)
    n = 5000; sold = rng.random(n) < 0.7; ratio = np.exp(rng.normal(0.1, 0.4, n)); est = np.exp(rng.normal(9, 1.5, n))
    a = flat_rate_for_budget(0.01, est, sold, ratio)
    assert book_metrics(a, est, sold, ratio)["lgd"] <= 0.01 < book_metrics(a + 0.01, est, sold, ratio)["lgd"]


def test_threshold_calibration_hits_budget_with_informative_scores():
    rng = np.random.default_rng(2)
    n = 8000; p_unsold = rng.uniform(0.05, 0.6, n); sold = rng.random(n) > p_unsold
    ratio = np.exp(rng.normal(0.1, 0.3, n)); est = np.ones(n); grid = np.round(np.arange(0.3, 0.81, 0.01), 2)
    pred = np.maximum.accumulate(p_unsold[:, None] * expected_loss(grid, [False], [np.nan]) / grid, axis=1)
    lam = calibrate_threshold(0.01, pred, grid, est, sold, ratio)
    a = advance_from_curve(pred, grid, lam)
    m = book_metrics(a, est, sold, ratio)
    flat = flat_rate_for_budget(0.01, est, sold, ratio)
    assert m["lgd"] <= 0.01 and m["credit_share"] > flat      # ranking risk buys credit


def test_walk_forward_never_looks_ahead():
    years = np.repeat(np.arange(2000, 2010), 5)
    for t, tr, ca, te in walk_forward(years, first_test=2004):
        assert years[tr].max() < years[ca].min() <= years[ca].max() < t == years[te].min()


def test_premium_inversion_recovers_round_hammer():
    tiers = SCHEDULES["25/50k-20/1M-12"]
    hammer = np.array([8_000.0, 100_000.0, 2_500_000.0])
    incl = np.array([10_000.0, 62_500 + 60_000, 62_500 + 1_140_000 + 1_680_000])
    assert np.allclose(invert_premium(incl, tiers), hammer) and is_round(hammer).all()


def test_trailing_features_exclude_same_day_and_future_lots():
    import pandas as pd
    from artlend.features import _trailing
    rng = np.random.default_rng(3)
    n = 400
    d = pd.DataFrame({"artist": rng.choice(list("ABC"), n),
                      "date": pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
                      "x": rng.random(n)})
    fast = _trailing(d, "artist", 365, ["x"]).x.to_numpy()
    for i in rng.choice(n, 40, replace=False):
        r = d.iloc[i]
        window = d[(d.artist == r.artist) & (d.date < r.date) & (d.date >= r.date - pd.Timedelta(days=365))]
        assert abs(fast[i] - window.x.sum()) < 1e-9


def test_fractional_logit_recovers_probabilities():
    import scipy.sparse as sp
    from artlend.models import fit_logit, predict_logit
    rng = np.random.default_rng(4)
    z = rng.normal(size=(4000, 1))
    p = 1 / (1 + np.exp(-(0.5 + 1.5 * z[:, 0])))
    m = fit_logit(sp.csr_matrix(z), p, C=100.0)          # the target is the probability itself
    assert np.abs(predict_logit(m, sp.csr_matrix(z)) - p).max() < 0.02


def test_bootstrap_point_estimate_matches_direct_calculation():
    import pandas as pd
    from artlend.lending import gain_over_flat
    from artlend.report import bootstrap_gain
    rng = np.random.default_rng(5)
    n = 3000
    d = pd.DataFrame({"est_low_usd_real": np.exp(rng.normal(9, 1.5, n)), "o_sold": rng.random(n) < 0.7,
                      "ratio": np.exp(rng.normal(0.1, 0.4, n)), "gbm_0.01": rng.uniform(0.4, 0.6, n),
                      "date": pd.Timestamp("2012-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")})
    b = bootstrap_gain(d, "gbm", 0.01, n_boot=20)
    g = gain_over_flat(d["gbm_0.01"].to_numpy(), d.est_low_usd_real.to_numpy(), d.o_sold.to_numpy(), d.ratio.to_numpy())
    assert abs(b["extra_credit_pp"] - g["extra_credit_pp"]) < 1e-9 and abs(b["lgd_vs_flat"] - g["lgd_vs_flat"]) < 1e-9


def test_empirical_unsold_value_agrees_with_the_uniform_it_samples():
    from artlend.lending import EmpiricalUnsoldValue
    u, e = UnsoldValue(0.44, 0.70), EmpiricalUnsoldValue(np.linspace(0.44, 0.70, 20001))
    a = np.array([0.35, 0.45, 0.50, 0.60, 0.75])
    assert np.abs(expected_loss(a[None, :], [[False]], [[np.nan]], 0.10, e)
                  - expected_loss(a[None, :], [[False]], [[np.nan]], 0.10, u)).max() < 1e-4
    assert np.abs(shortfall_prob(a[None, :], [[False]], [[np.nan]], 0.10, e)
                  - shortfall_prob(a[None, :], [[False]], [[np.nan]], 0.10, u)).max() < 1e-3


def test_two_tier_rule_respects_budget_and_uses_the_safer_tier():
    from artlend.lending import two_tier_rates_for_budget
    rng = np.random.default_rng(6)
    n = 6000; big = rng.random(n) < 0.2; est = np.where(big, 1e6, 1e4)
    sold = rng.random(n) > np.where(big, 0.10, 0.40)             # expensive works fail less often
    ratio = np.exp(rng.normal(0.1, 0.3, n))
    a_small, a_big = two_tier_rates_for_budget(0.01, big, est, sold, ratio)
    flat = flat_rate_for_budget(0.01, est, sold, ratio)
    m = book_metrics(np.where(big, a_big, a_small), est, sold, ratio)
    assert a_big > a_small and m["lgd"] <= 0.01 and m["credit_share"] >= flat


def test_reoffered_unsold_work_is_found_once_with_its_next_outcome():
    import pandas as pd
    from artlend.reoffer import reoffered_unsold
    row = dict(artist="A", title="Red Field", work_year=1990.0, height=40.0, width=30.0, genre="Painting",
               material_code="7", house="H", est_low_usd_real=100.0, hammer_usd_real=np.nan, sold=False)
    t = pd.DataFrame([
        {**row, "lot_id": 1, "date": pd.Timestamp("2010-05-01")},                                      # fails
        {**row, "lot_id": 2, "date": pd.Timestamp("2011-05-01"), "est_low_usd_real": 70.0,
         "sold": True, "hammer_usd_real": 65.0},                                                         # returns, sells
        {**row, "lot_id": 3, "date": pd.Timestamp("2010-05-01"), "title": "Untitled"},                   # no usable title
        {**row, "lot_id": 4, "date": pd.Timestamp("2010-05-01"), "genre": "Print", "title": "Blue"},     # editioned medium
        {**row, "lot_id": 5, "date": pd.Timestamp("2012-05-01"), "title": "Blue", "genre": "Print"},
    ])
    r, n_unsold = reoffered_unsold(t)
    assert len(r) == 1 and r.lot_id.iloc[0] == 1 and n_unsold == 1
    assert abs(r.est_ratio.iloc[0] - 0.70) < 1e-12 and abs(r.resale_ratio.iloc[0] - 0.65) < 1e-12


def test_paired_gain_is_the_difference_of_the_two_gains():
    import pandas as pd
    from artlend.lending import gain_over_flat
    from artlend.report import paired_gain
    rng = np.random.default_rng(7)
    n = 3000
    d = pd.DataFrame({"est_low_usd_real": np.exp(rng.normal(9, 1.5, n)), "o_sold": rng.random(n) < 0.7,
                      "ratio": np.exp(rng.normal(0.1, 0.4, n)), "gbm_0.01": rng.uniform(0.4, 0.6, n),
                      "est_only_0.01": rng.uniform(0.45, 0.55, n),
                      "date": pd.Timestamp("2012-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")})
    g = lambda c: gain_over_flat(d[c].to_numpy(), d.est_low_usd_real.to_numpy(), d.o_sold.to_numpy(),
                                 d.ratio.to_numpy())["extra_credit_pp"]
    p = paired_gain(d, "gbm", "est_only", 0.01, n_boot=50)
    assert abs(p["difference_pp"] - (g("gbm_0.01") - g("est_only_0.01"))) < 1e-9 and p["ci_low"] <= p["ci_high"]
