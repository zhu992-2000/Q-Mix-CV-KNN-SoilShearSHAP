# -*- coding: utf-8 -*-
"""Sensitivity: source-grouped cross-validation.

No source appears in both the training and the test fold, so the result is a
cross-source estimate rather than an in-distribution estimate.

Usage:
    python analysis/sensitivity/grouped_cv.py --data data/example_synthetic_184.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import qmixcv_pipeline as qm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = qm.load_data(args.data)
    qm.describe(df)
    print(f"\nsources: {df.source_id.nunique()}  ->  GroupKFold({args.folds})")
    qm.run_grouped_cv(df, n_splits=args.folds)


if __name__ == "__main__":
    main()
