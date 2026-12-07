"""Run the project from the raw file to the tables and figures.

    python scripts/run_pipeline.py --raw data/raw/transactions.csv
    python scripts/run_pipeline.py --from-stage 2      # start from the shipped model table
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
from artlend import pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(pipeline.find_raw()), help="path to transactions.csv from Figshare")
    ap.add_argument("--from-stage", type=int, default=1, help="1 clean, 2 base, 3 robustness, 4 diagnostics, 5 report")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    pipeline.run_all(a.raw, a.from_stage, a.n_boot)
