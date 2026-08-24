#!/usr/bin/env python3
"""Command-line wrapper for the full leakage-controlled Q-Mix-CV analysis.

The public workflow prints numerical summaries to the console and does not
write CSV/Excel result tables or sample-level predictions to disk.
"""
import argparse
import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="Input .csv/.xlsx/.xls dataset")
parser.add_argument("--grid-profile", choices=["full", "compact"], default="full")
parser.add_argument("--debug", action="store_true", help="Run only two outer folds for workflow debugging; never use for manuscript results.")
args = parser.parse_args()

os.environ["QMIX_DATA_PATH"] = str(Path(args.data).resolve())
os.environ["QMIX_GRID_PROFILE"] = args.grid_profile
os.environ["QMIX_DEBUG"] = "1" if args.debug else "0"

runpy.run_path(str(ROOT / "src" / "qmixcv_pipeline.py"), run_name="__main__")
