# -*- coding: utf-8 -*-
"""Command-line entry point for the Q-Mix-CV pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qmixcv_pipeline as qm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Q-Mix-CV pipeline")
    ap.add_argument("--data", required=True, help="CSV/XLSX with the 14 inputs, c and phi")
    ap.add_argument("--task", default="main",
                    choices=["main", "ablation", "input", "grouped", "all"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--models", default="KNN,RF,GBR",
                    help="comma-separated subset of KNN,RF,GBR,1D-CNN")
    args = ap.parse_args()

    df = qm.load_data(args.data)
    qm.describe(df)

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.task in ("main", "all"):
        qm.run_repeated_holdout(df, repeats=args.repeats, models=models)
    if args.task in ("ablation", "all"):
        qm.run_ablation(df, repeats=args.repeats)
    if args.task in ("input", "all"):
        qm.run_input_comparison(df, repeats=args.repeats)
    if args.task in ("grouped", "all"):
        qm.run_grouped_cv(df)


if __name__ == "__main__":
    main()
