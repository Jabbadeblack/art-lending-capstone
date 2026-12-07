"""Writes notebooks/art_lending_capstone.ipynb. The notebook is a thin,
readable front end: all logic lives in src/artlend."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# How much can you lend against a work of art?
### A machine-learning collateral model for art-secured lending

**AI for Finance capstone (Type A). Oscar Lin, Master in Finance, IE.**

Art lenders advance about 50% of a work's low auction estimate, the same for every work. This notebook asks
whether a model that knows the artist's record, the auction house and the state of the market can set that
advance rate work by work, and what that is worth to a lender.

The notebook runs from the raw public file to every table and figure in the manuscript:

| Step | What it does | Time |
| --- | --- | --- |
| 1 | Download and clean 114,283 auction lots | 1 min |
| 2 | Walk-forward experiment, base case | 3 min |
| 3 | Robustness: other assumptions, the 2008 crash, ablations | 9 min |
| 4 | Diagnostics and feature attributions | 1 min |
| 5 | Tables, figures, confidence intervals | 1 min |

All logic lives in the `artlend` package (`src/artlend`); the notebook only calls it and shows the results.
Data: Lee et al. (2024), *Scientific Reports*, Figshare item 24746268, CC BY 4.0.
""")

md("## 0. Setup")
code('''
# Find the project folder. In Colab, clone the repository first (set REPO_URL), then install the pinned packages.
import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/Jabbadeblack/art-lending-capstone.git"
root = Path.cwd()
if not (root / "src" / "artlend").exists():
    root = root.parent if (root.parent / "src" / "artlend").exists() else root / "art-lending-capstone"
if not (root / "src" / "artlend").exists():
    assert REPO_URL, "Set REPO_URL above, or upload and unzip the project folder next to this notebook."
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(root)], check=True)
os.chdir(root)
sys.path.insert(0, str(root / "src"))
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("project folder:", root)
''')
code('''
import json, warnings
import numpy as np, pandas as pd
from IPython.display import Image, display
warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

from artlend import pipeline as P, lending as L, demo
from artlend.features import FEATURES, GROUPS
''')

md("""
## 1. Data

The raw file is downloaded from Figshare (56 MB). Three problems have to be solved before it can be used for a
lending question, and each one would bias the answer if ignored:

1. **What a "price" is changes in 2007.** Until 2006 the file reports hammer prices. From 2007 most prices
   include the buyer's premium (12 to 25%), while estimates always refer to the hammer price. The premium
   schedules are not in the file. For each house, currency and quarter the code picks, from a library of
   schedules, the one under which the recovered hammer prices are round numbers, because bids move in round
   increments.
2. **Unsold works are recorded only from autumn 2007.** A lender's main risk is that the work does not sell, so
   the modelling sample starts in October 2007. Earlier sales are used only as price history.
3. **Currencies and inflation.** Estimates are in the sale currency. They are converted with the exchange rate
   implied by the file's own sold lots and deflated to January 2015 dollars with the US CPI.
""")
code('''
import urllib.request
RAW = P.find_raw()
URL = "https://ndownloader.figshare.com/files/43477992"      # transactions.csv, Figshare item 24746268
if not RAW.exists():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW)
print(f"{RAW.name}: {RAW.stat().st_size:,} bytes (expected 56,466,761)")
''')
code('''
table, filters = P.stage_clean(RAW)
display(pd.Series(filters, name="lots").to_frame())
print(f"modelling sample: {len(table):,} lots, {table.artist.nunique()} artists, {table.house.nunique()} auction houses, "
      f"{table.sold.mean():.1%} sold")
display(Image("reports/figures/fig1_what_the_file_records.png", width=760)) if Path("reports/figures/fig1_what_the_file_records.png").exists() else None
print(json.dumps(json.load(open("data/processed/hammer_recovery_quality.json")), indent=1))
''')

md("""
## 2. The lending arithmetic

Everything is measured per dollar of low estimate `E`. The lender advances `a x E`. If the borrower defaults,
the work goes to auction:

* if it **sells** at hammer price `H`, the lender nets `(1 - c) x H` with selling cost `c = 10%`;
* if it **fails to sell**, the lender holds a "burned" work whose value is not observed. The base case assumes
  it is worth between 44% and 70% of the low estimate, uniformly: 70% is the average reserve price
  (Ashenfelter and Graddy, 2011) and 44% applies the 37% discount that failed works suffer when they return
  (Beggs and Graddy, 2008).

The loss is the shortfall between the loan and what is recovered. **Loss given default (LGD)** of a loan book is
dollars lost per dollar lent if every loan defaults.
""")
code('''
# One work, low estimate 100: a 50% loan against a work that sells at 60, and against one that fails to sell
print("sold at 60:     recover 54, loss on a 50 loan =", 100 * L.expected_loss(0.50, [True], [0.60])[0])
print("fails to sell:  expected loss on a 50 loan    =", round(100 * L.expected_loss(0.50, [False], [np.nan])[0], 2))
print("fails to sell:  probability the 50 loan is not covered =", round(L.shortfall_prob(0.50, [False], [np.nan])[0], 3))
''')

md("""
## 3. Features a lender could know, and no look-ahead

29 features in five groups: the estimate itself, the artist's auction record, the auction house, the state of
the market, and traits of the work. Every history feature for a lot sold on day *t* uses only sales strictly
before *t*; lots sold on the same day never see each other (`features._trailing`, tested in `tests/`).
""")
code('''
display(pd.DataFrame([{"group": g, "features": ", ".join(P.FEATURE_LABELS[f] for f in cols)} for g, cols in
                      {"the estimate": ["log_est_low", "est_spread"], **GROUPS}.items()]).style.hide(axis="index"))
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "tests"], capture_output=True, text=True,
                   env={**os.environ, "PYTHONPATH": "src"})
print(r.stdout[-200:])
''')

md("""
## 4. Walk-forward experiment

For each test half-year from 2009H2 to 2015H1: train on everything up to one year before, calibrate on the most
recent year, then set an advance rate for every lot in the test half-year. Nothing from the test half-year or
later is ever used.

**The policy.** Lending one more dollar against a work loses that dollar exactly when the proceeds fall short,
so the marginal expected loss equals the shortfall probability. Credit is maximised for a given loss budget when
that probability is equal across loans. The model therefore predicts, for each work, the shortfall probability
at advance rates from 30% to 80% (one gradient-boosting model per rate), and lends up to the point where the
predicted probability reaches a common threshold. The threshold is set on the calibration year so that realised
LGD equals the budget: the model only ranks works, realised outcomes set the level of risk.

**Benchmarks**, all calibrated to the same budget on the same data: a flat rule (one rate for every work, the
industry practice), gradient boosting on the estimate alone, and a logistic regression on all features.
""")
code('''
advances, settings = P.stage_base()
''')

md("## 5. Robustness, diagnostics and the report\n\nEach robustness run repeats the whole walk-forward (training, calibration, test) under one changed assumption.")
code('''
P.stage_robustness()
P.stage_diagnostics()
res = P.stage_report()
''')

md("""
## 6. Results

### 6.1 Main result: more credit at the same loss, but not much more
""")
code('''
T = lambda name: pd.read_csv(f"reports/tables/{name}.csv")
main = T("main_results")
show = main.pivot(index="budget", columns="policy", values=["credit_share", "lgd"])[
    [(m, p) for m in ("credit_share", "lgd") for p in ("flat", "est_only", "linear", "gbm")]]
display(show.style.format("{:.2%}"))
display(Image("reports/figures/fig2_lending_frontier.png", width=900))
display(T("bootstrap_gain").query("case.str.startswith('gbm')").style.hide(axis="index").format(precision=3))
print("A fixed 50% advance on the same loans:", {k: round(v, 4) for k, v in res["fixed_50"].items()})
''')
md("""
`extra_credit_pp` is the credit the policy extends beyond the flat rule that has the same realised LGD, in
percentage points of low-estimate value. `lgd_vs_flat` is its LGD relative to the flat rule that lends the same
amount. Intervals resample whole auction days.

### 6.2 The model ranks risk well
""")
code('''
display(T("risk_deciles").style.hide(axis="index").format(precision=3))
display(Image("reports/figures/fig3_risk_deciles.png", width=820))
''')
md("### 6.3 Stability over time")
code('''
display(T("by_period").style.hide(axis="index").format(precision=4))
display(Image("reports/figures/fig5_lgd_by_half_year.png", width=700))
''')
md("### 6.4 Robustness: other assumptions, the 2008 crash, feature ablations, stale appraisals")
code('''
rob = T("robustness")
display(rob[rob.budget == 0.01].drop(columns=["run", "budget"]).style.hide(axis="index").format(precision=4))
print("LGD if prices fall between appraisal and liquidation (policies calibrated to 1%):")
display(T("stale_appraisal").style.hide(axis="index").format("{:.2%}"))
print("LGD of the base-case policies if unsold works are worth something else:")
display(T("misspecified_unsold_value").style.hide(axis="index").format({c: "{:.2%}" for c in ("fixed_50", "flat", "gbm")}))
display(T("by_group").style.hide(axis="index").format(precision=4))
''')
md("### 6.5 What the model learned, and how it compares with Aubry et al. (2023)")
code('''
display(Image("reports/figures/fig4_risk_drivers.png", width=760))
display(pd.Series(res["diagnostics"], name="value").to_frame())
''')

md("""
## 7. Demo: an advance-rate calculator

Three works from the last test year with similar estimates and very different predicted risk. The model lends
against each one up to the point where its predicted shortfall probability reaches the common threshold.
""")
code('''
d = demo.lots(advances, table)
period = "2014H2"
thr = settings[(settings.policy == "gbm") & (settings.period == period) & np.isclose(settings.budget, 0.01)].threshold.iloc[0]
picks = demo.examples(d, period)
fig = demo.fig_curves(d, picks, threshold=thr, path="reports/figures/fig6_demo_curves.png")
display(pd.concat([demo.quote(d, i) for i in picks], axis=1).T.reset_index(drop=True).T)
''')
code('''
# Try any work in the test period: search by artist, then quote a lot
d[d.artist.str.contains("Richter") & (d.period == "2012H1")].nlargest(5, "est_low_usd_real")[
    ["lot_id", "artist", "title", "house", "date", "est_low_usd_real", "model_advance", "flat_advance", "o_sold", "hammer_to_low"]]
''')

md("""
## Notes on reproducibility

* Random seeds are fixed and LightGBM runs in deterministic mode. Results may differ in the last decimals across
  machines and package versions.
* `python scripts/run_pipeline.py` runs the same five stages from the command line; `--from-stage 2` starts
  from the shipped modelling table without the raw file.
* `python -m pytest tests` checks the lending arithmetic, the calibration, the walk-forward splits and that
  history features cannot see the future.
* Generative AI (Claude, Anthropic) was used to help write and review code and text; see the manuscript's
  acknowledgement.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "art_lending_capstone.ipynb"
nbf.write(nb, out)
print("wrote", out)
