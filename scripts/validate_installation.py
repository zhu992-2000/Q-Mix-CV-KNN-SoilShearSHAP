# -*- coding: utf-8 -*-
"""Smoke test: load the bundled example data and run a single hold-out.

It does NOT reproduce the manuscript numbers; it only checks that the
installation, the data schema and the computational path are working.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qmixcv_pipeline as qm  # noqa: E402


def main():
    data = ROOT / "data" / "example_synthetic_184.csv"
    df = qm.load_data(data)
    qm.describe(df)

    tr, te = qm.split_70_30(df, seed=20261201)
    print(f"\n70/30 split -> train {len(tr)}, test {len(te)}")

    X = df[qm.FEATURES14].to_numpy(float)
    for target in qm.TARGETS:
        cfg = qm.CONFIG[target]
        y = df[target].to_numpy(float)
        m = qm._score_holdout(X, y, tr, te, cfg, "KNN", cfg["knn"], 20261201,
                              p5=9, coarse=list(range(10, 14)))
        print(f"  {target:4s} KNN single hold-out: "
              f"R2={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}")
    print("\nInstallation OK. Use scripts/run_main.py for the full analysis.")


if __name__ == "__main__":
    main()
