# -*- coding: utf-8 -*-
"""Sensitivity: 1D-CNN feature-order test and approximate prediction intervals.

1. Feature-order test: the encoded input columns are permuted and the 1D-CNN is
   refitted with the same split and the same training settings.
2. Prediction intervals: split-conformal residuals from the training-calibration
   fold are used to construct approximate 95% intervals for the KNN model.

Usage:
    python analysis/sensitivity/cnn_order_and_intervals.py --data data/example_synthetic_184.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import qmixcv_pipeline as qm  # noqa: E402


def cnn_order_test(df, permutations=5, seed=20261201):
    try:
        import tensorflow  # noqa: F401
    except Exception:
        print("TensorFlow not installed; skipping the 1D-CNN feature-order test.")
        return
    tr, te = qm.split_70_30(df, seed)
    rng = np.random.default_rng(seed)
    for target in qm.TARGETS:
        cfg = qm.CONFIG[target]
        X = df[qm.FEATURES14].to_numpy(float)
        y = df[target].to_numpy(float)
        base = qm._score_holdout(X, y, tr, te, cfg, "1D-CNN", (8, 0.01, 160), seed,
                                 p5=9, coarse=list(range(10, 14)))
        vals = []
        for _ in range(permutations):
            order = rng.permutation(X.shape[1])
            m = qm._score_holdout(X[:, order], y, tr, te, cfg, "1D-CNN", (8, 0.01, 160),
                                  seed, p5=None, coarse=None)
            vals.append(m["R2"])
        print(f"{target:4s} 1D-CNN  original R2={base['R2']:.4f}   "
              f"permuted mean={np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f} (n={len(vals)})")


def conformal_intervals(df, seed=20261201, alpha=0.05):
    tr, te = qm.split_70_30(df, seed)
    X = df[qm.FEATURES14].to_numpy(float)
    n_cal = max(int(0.2 * len(tr)), 5)
    cal, fit = tr[:n_cal], tr[n_cal:]
    for target in qm.TARGETS:
        cfg = qm.CONFIG[target]
        y = df[target].to_numpy(float)
        m_cal = qm._score_holdout(X, y, fit, cal, cfg, "KNN", cfg["knn"], seed,
                                  p5=9, coarse=list(range(10, 14)))
        # absolute residuals on the calibration fold
        g = qm.fit_geometry(X[fit], y[fit], cfg)
        Zfit = qm.encode(X[fit], g, cfg, 9, list(range(10, 14)))
        A, b = qm.augment(X[fit], y[fit], cfg, seed, qm.neighbour_order(Zfit))
        ZA = qm.encode(A, g, cfg, 9, list(range(10, 14)))
        p_cal = qm.inv(qm.fit_predict("KNN", cfg["knn"], ZA, qm.fwd(b, cfg),
                                      qm.encode(X[cal], g, cfg, 9, list(range(10, 14))), seed), cfg)
        resid = np.abs(y[cal] - p_cal)
        q = float(np.quantile(resid, 1 - alpha))
        m_te = qm._score_holdout(X, y, tr, te, cfg, "KNN", cfg["knn"], seed,
                                 p5=9, coarse=list(range(10, 14)))
        print(f"{target:4s} conformal 95% half-width = {q:.3f}   test R2={m_te['R2']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--permutations", type=int, default=5)
    args = ap.parse_args()

    df = qm.load_data(args.data)
    print("=== 1D-CNN feature-order sensitivity ===")
    cnn_order_test(df, permutations=args.permutations)
    print("\n=== Split-conformal prediction intervals (KNN) ===")
    conformal_intervals(df)


if __name__ == "__main__":
    main()
