# -*- coding: utf-8 -*-
"""Sensitivity: alpha x ratio grid for the local Mixup (KNN, repeated hold-outs).

Usage:
    python analysis/sensitivity/augmentation_sensitivity.py --data data/example_synthetic_184.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import qmixcv_pipeline as qm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--alphas", default="0.6,1.0,2.0")
    ap.add_argument("--ratios", default="1.0,3.0,5.0")
    args = ap.parse_args()

    df = qm.load_data(args.data)
    X = df[qm.FEATURES14].to_numpy(float)
    alphas = [float(a) for a in args.alphas.split(",")]
    ratios = [float(r) for r in args.ratios.split(",")]

    rows = []
    for target in qm.TARGETS:
        y = df[target].to_numpy(float)
        for alpha in alphas:
            for ratio in ratios:
                vals = []
                for i in range(args.repeats):
                    tr, te = qm.split_70_30(df, 2026112001 + i)
                    cfg = dict(qm.CONFIG[target], alpha=alpha, ratio=ratio)
                    try:
                        m = qm._score_holdout(X, y, tr, te, cfg, "KNN", cfg["knn"],
                                              2026112001 + i, p5=9, coarse=list(range(10, 14)))
                        vals.append(m["R2"])
                    except Exception:
                        continue
                rows.append(dict(target=target, alpha=alpha, ratio=ratio,
                                 R2_mean=float(np.mean(vals)) if vals else np.nan,
                                 R2_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan))
    out = pd.DataFrame(rows)
    print("\n=== Augmentation sensitivity (KNN, mean R²) ===")
    print(out.pivot_table(index=["target", "alpha"], columns="ratio", values="R2_mean").round(4).to_string())


if __name__ == "__main__":
    main()
