# How much can you lend against a work of art?

A machine-learning collateral model for art-secured lending.
AI for Finance capstone (Type A), Master in Finance, IE. Oscar Lin, December 2026.

## The question

Art lenders advance about 50% of a work's low auction estimate, the same rate for every work. This project
asks whether a model that knows the artist's auction record, the auction house and the state of the market can
set the advance rate work by work, and what that is worth to a lender. Value is measured the way a credit
officer would measure it: credit extended against loss given default (LGD) if the collateral has to be sold at
auction, out of sample, against the flat rule.

## What it finds

Test set: 52,819 auction lots, 2009H2 to 2015H1, $4.4bn of low-estimate value, never used for training or calibration.

| Policy, calibrated to a 1% LGD budget | Credit extended (% of low estimate) | Realised LGD | Extra credit vs flat rule at equal LGD |
| --- | --- | --- | --- |
| Flat rule (one rate for every work) | 49.3% | 0.88% | 0 |
| Logistic regression, all features | 50.6% | 1.08% | 0.0 pp (95% CI -0.5 to +0.6) |
| Gradient boosting, estimate only | 50.3% | 0.96% | +0.4 pp (+0.1 to +0.6) |
| Gradient boosting, all features | 50.9% | 1.02% | +0.7 pp (+0.15 to +1.2) |

* The model ranks collateral risk well: from the safest to the riskiest tenth of works, the share that fails to
  sell rises from 17% to 52% and the LGD of a flat 50% loan from 1.0% to 2.8%.
* That ranking converts into a modest gain: 0.7 percentage points more credit at the same LGD, or about 10%
  lower LGD at the same volume. The gain grows with risk appetite (+2.4 points at a 4% budget).
* A flat 50% advance realises an LGD of about 1% under the base assumptions. Its safety depends mostly on what an
  unsold work is worth, which nobody observes: 0.05% if unsold works are worth 70% of the low estimate, 4.2% if
  they are worth 44%.
* The model does not protect against market-wide falls. In the 2008 crash test both rules overshoot the budget
  and the model does slightly worse than the flat rule.

## Run it

**Google Colab or Jupyter.** Open `notebooks/art_lending_capstone.ipynb` and run all cells (about 15 minutes).
It downloads the raw file from Figshare, cleans it, runs the experiment and draws every table and figure. In
Colab, open it from GitHub:
https://colab.research.google.com/github/Jabbadeblack/art-lending-capstone/blob/main/notebooks/art_lending_capstone.ipynb
The first code cell clones this repository and installs the pinned packages.

**Command line.**

```
pip install -r requirements.txt
python scripts/run_pipeline.py                                   # everything; finds transactions.csv under data/raw
python scripts/run_pipeline.py --from-stage 2                    # from the shipped modelling table, no raw file needed
python -m pytest tests                                           # 10 tests (set PYTHONPATH=src)
```

Tested with Python 3.13 and the package versions pinned in `requirements.txt`. Seeds are fixed and LightGBM runs
in deterministic mode; the last decimals can differ across machines.

## Data

* **Auction lots:** Lee, K. et al. (2024), "Social signals predict
  contemporary art prices better than visual features, particularly in emerging markets", *Scientific Reports*.
  Data on Figshare, item 24746268, `transactions.csv`, licence CC BY 4.0:
  https://springernature.figshare.com/articles/dataset/Buying_a_Work_of_Art_or_an_Artist_Exploring_the_Impact_of_Visual_and_Social_Features_on_Art_Prices/24746268
  114,283 lots, 842 artists, 1960 to 2015. `data/processed/model_table.parquet` is derived from it (cleaned,
  with features) and is shared under the same licence.
* **US CPI, S&P 500, long interest rate:** Robert Shiller's monthly dataset, via
  https://github.com/datasets/s-and-p-500 (`data/external/shiller_sp500_cpi_monthly.csv`).

## Method in one page

1. **Clean** (`src/artlend/data.py`). Recover hammer prices from premium-inclusive prices by inferring each
   house's buyer's premium schedule; start the sample in October 2007, when unsold lots begin to be recorded;
   convert to January 2015 US dollars.
2. **Features** (`features.py`). 29 features a lender could know on the appraisal date: the estimate, the
   artist's record, the auction house, the market, the work. History windows end the day before the sale.
3. **Lending arithmetic** (`lending.py`). Loss on a defaulted loan if the work sells (hammer price net of a 10%
   selling cost) or fails to sell (value uniform between 44% and 70% of the low estimate).
4. **Policy** (`models.py`, `experiment.py`). One gradient-boosting model per advance rate predicts the
   probability that proceeds fall short of the loan. Each work gets the highest advance rate whose predicted
   shortfall probability is below a common threshold, the first-order condition for maximising credit under a
   loss budget. The threshold is calibrated on the most recent year so that realised LGD equals the budget.
5. **Evaluation** (`splits.py`, `report.py`). Walk-forward by half-year with an expanding training window, 12
   test half-years. Bootstrap confidence intervals resample auction days.
6. **Robustness** (`pipeline.py`). Other values for unsold works and selling costs, the 2008 crash, falling
   prices between appraisal and sale, leave-one-group-out ablations, subgroups.

## Repository

```
notebooks/art_lending_capstone.ipynb   the whole project, start to finish
src/artlend/                           data, features, lending, models, experiment, diagnostics, report, pipeline, demo
scripts/run_pipeline.py                command-line entry point
scripts/make_notebook.py               regenerates the notebook
tests/test_core.py                     unit tests
data/external/                         macro series
data/processed/                        cleaned modelling table and data-quality summaries
results/                               advance rates for every test lot under every run
reports/tables, reports/figures        every table and figure in the manuscript; reports/results.json has the headline numbers
```

## Limits

Auction lots stand in for loan collateral; no loan-level art lending data is public. The sample is contemporary
artists at auction, 2007 to 2015. The value of an unsold work is assumed, not observed. Hammer prices after 2007
are recovered, not reported. The policy design was revised during the project after looking at pooled test
results; the manuscript says how.

## Use of generative AI

Claude (Anthropic) was used to help design, write and review the code and text. The author reviewed and can
explain every component.
