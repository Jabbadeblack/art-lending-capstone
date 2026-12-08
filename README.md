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

| Policy, calibrated to a 1% LGD budget | Credit extended (% of low estimate) | Realized LGD | Extra credit vs flat rule at equal LGD (95% interval) |
| --- | --- | --- | --- |
| Flat rule (one rate for every work) | 49.3% | 0.88% | 0 |
| Two-tier rule (one rate below $250,000, one above) | 50.2% | 0.99% | +0.21 pp (-0.04 to +0.47) |
| Logistic regression, all features | 50.6% | 1.08% | -0.01 pp (-0.50 to +0.56) |
| Gradient boosting, estimate only | 50.3% | 0.96% | +0.35 pp (+0.08 to +0.64) |
| Gradient boosting, all features | 50.9% | 1.02% | +0.66 pp (+0.15 to +1.17) |

* The model ranks collateral risk well: from the safest to the riskiest tenth of works, the share that fails to
  sell rises from 17% to 52% and the LGD of a flat 50% loan from 1.0% to 2.8%.
* That ranking converts into a modest gain: 0.66 percentage points more credit at the same LGD, or about 10%
  lower LGD at the same volume. The gain grows with risk appetite (+2.4 points at a 4% budget).
* Paired tests (`reports/tables/paired_comparison.csv`): the model beats the logistic regression (+0.67, 0.15 to
  1.15) and the two-tier rule (+0.45, 0.01 to 0.85). Its edge over the estimate-only model (+0.31, -0.12 to 0.71)
  is not significant at the 1% budget and becomes so from a 3% budget.
* About 95% of the LGD of a 50% advance comes from lots that fail to sell, so the result rests on what an unsold
  work is worth: 0.05% if it is worth 70% of the low estimate, 4.2% if it is worth 44%.
* The file gives direct evidence on that value (`src/artlend/reoffer.py`). 771 of 6,217 identifiable unsold works
  come back to auction. 54% then sell, at a median of 67% of the original low estimate; one in six fetches less
  than 44%. Valued that way, a 50% advance loses 1.8% to 3.2%, not 1%.
* The model does not protect against market-wide falls. In the 2008 crash test both rules overshoot the budget
  and the model does worse than the flat rule.

## Run it

**Google Colab or Jupyter.** Open `notebooks/art_lending_capstone.ipynb` and run all cells (about 20 minutes on a
free Colab machine or a laptop; no GPU). In Colab, open it from GitHub:
https://colab.research.google.com/github/Jabbadeblack/art-lending-capstone/blob/main/notebooks/art_lending_capstone.ipynb

The notebook also works **on its own**: upload the single `.ipynb` file to Colab (File, Upload notebook) and run
all cells. Its first code cell looks for the project code next to the notebook, then tries to clone this
repository, and if neither works unpacks a copy of the code that is stored inside the notebook. It then downloads
the raw auction file from Figshare, cleans it, runs the experiment and draws every table and figure. If the
download is blocked, the cell says where to put `transactions.csv` by hand.

**Command line.**

```
pip install -r requirements.txt
python scripts/run_pipeline.py                                   # everything; finds transactions.csv under data/raw
python scripts/run_pipeline.py --from-stage 2                    # from the shipped modeling table, no raw file needed
python -m pytest tests                                           # 14 tests (set PYTHONPATH=src)
```

The shipped results were produced with Python 3.13 and the package versions pinned in `requirements.txt`. Seeds
are fixed and LightGBM runs in deterministic mode. With other package versions (Colab installs its own) the last
decimals can differ; the notebook prints the versions it ran with.

## Data

* **Auction lots:** Lee, K. et al. (2024), "Social signals predict
  contemporary art prices better than visual features, particularly in emerging markets", *Scientific Reports*.
  Data on Figshare, item 24746268, `transactions.csv`, license CC BY 4.0:
  https://springernature.figshare.com/articles/dataset/Buying_a_Work_of_Art_or_an_Artist_Exploring_the_Impact_of_Visual_and_Social_Features_on_Art_Prices/24746268
  114,283 lots, 842 artists, 1960 to 2015. `data/processed/model_table.parquet` is derived from it (cleaned,
  with features) and is shared under the same license.
* **US CPI, S&P 500, long interest rate:** Robert Shiller's monthly dataset, via
  https://github.com/datasets/s-and-p-500 (`data/external/shiller_sp500_cpi_monthly.csv`).

## Method in one page

1. **Clean** (`src/artlend/data.py`). Recover hammer prices from premium-inclusive prices by inferring each
   house's buyer's premium schedule; start the sample in October 2007, when unsold lots begin to be recorded;
   convert to January 2015 US dollars.
2. **Features** (`features.py`). 29 features a lender could know on the appraisal date: the estimate, the
   artist's record, the auction house, the market, the work. History windows end the day before the sale.
3. **Lending arithmetic** (`lending.py`). Loss on a defaulted loan if the work sells (hammer price net of a 10%
   selling cost) or fails to sell (value uniform between 44% and 70% of the low estimate, less the same cost).
4. **Evidence on unsold works** (`reoffer.py`). Unsold paintings and works on paper are matched to later
   appearances of the same work (artist, title, year, size, medium) to see what they fetched.
5. **Policy** (`models.py`, `experiment.py`). One gradient-boosting model per advance rate predicts the
   probability that proceeds fall short of the loan. Each work gets the highest advance rate whose predicted
   shortfall probability is below a common threshold, the first-order condition for maximizing credit under a
   loss budget. The threshold is calibrated on the most recent year so that realized LGD equals the budget.
6. **Benchmarks.** A flat rule, a two-tier rule by size of the work, gradient boosting on the estimate alone and
   a logistic regression on all features, all calibrated to the same budget on the same data.
7. **Evaluation** (`splits.py`, `report.py`). Walk-forward by half-year with an expanding training window, 12
   test half-years. Bootstrap confidence intervals resample auction days; two policies are compared with a
   paired bootstrap on the same days.
8. **Robustness** (`pipeline.py`). Other values for unsold works (including what returned works fetched) and
   selling costs, the 2008 crash, falling prices between appraisal and sale, a model without anything known only
   at the sale, leave-one-group-out ablations, subgroups.
9. **Checks on the data repair** (`data.py`). The buyer's premium schedules inferred from round numbers are
   compared with the schedules Christie's and Sotheby's published for New York in 2012 to 2014 (99.8% of 4,491
   lots agree), and the price outliers that are dropped are counted by side.

## Repository

```
notebooks/art_lending_capstone.ipynb   the whole project, start to finish
src/artlend/                           data, features, lending, reoffer, models, experiment, diagnostics, report, pipeline, demo
scripts/run_pipeline.py                command-line entry point
scripts/make_notebook.py               regenerates the notebook (and the copy of the code stored inside it)
tests/test_core.py                     unit tests
data/external/                         macro series
data/processed/                        cleaned modeling table and data-quality summaries
results/                               advance rates for every test lot under every run
reports/tables, reports/figures        every table and figure in the manuscript; reports/results.json has the headline numbers
manuscript/Lin_Oscar_Capstone_Manuscript.pdf   the manuscript
```

## Limits

Auction lots stand in for loan collateral; no loan-level art lending data is public. The sample is contemporary
artists at auction, 2007 to 2015. The value of an unsold work is assumed in the base case; the works that return
to auction are a selected sample. Hammer prices after 2007 are recovered, not reported. The sale is assumed to
happen at the appraisal date. The policy design was revised during the project after looking at pooled test
results; the manuscript says how.

## Use of generative AI

Generative AI was used throughout this project. The tool was Claude (Anthropic), in its chat and coding
assistants. It was used for the literature search, the design and implementation of the data pipeline and the
models, the robustness analysis, and the drafting and editing of the manuscript. The author chose the topic and
the research question, directed and reviewed the work, and ran the code to verify the results.
