#!/usr/bin/env python3
"""Fast 70/30 KNN smoke test; this is NOT the manuscript analysis."""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qmixcv_pipeline as qm

# Public synthetic example only.
df = qm.load_raw_data(str(ROOT / "data" / "example_synthetic.csv"))
df = df.dropna(subset=["内摩擦角"]).iloc[:120].copy()
X = df[qm.FEATURE_COLUMNS].to_numpy(float)
y = df["内摩擦角"].to_numpy(float)
strata = qm.make_target_strata(y, q=5)
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    train_size=0.70,
    random_state=qm.RANDOM_STATE,
    stratify=strata,
)
model = qm.QMixRegressor(
    model_name="KNN",
    target_name="内摩擦角",
    mixup_k=5,
    mixup_alpha=0.4,
    aug_ratio=1,
    knn_n_neighbors=5,
    knn_weights="distance",
    knn_p=2,
    random_state=42,
)
model.fit(X_dev, y_dev)
pred = model.predict(X_test)
print("Installation check completed.")
print(f"Split: development={len(X_dev)}, independent_test={len(X_test)} (70/30)")
print("Predictions:", len(pred), "finite:", bool(np.isfinite(pred).all()))
