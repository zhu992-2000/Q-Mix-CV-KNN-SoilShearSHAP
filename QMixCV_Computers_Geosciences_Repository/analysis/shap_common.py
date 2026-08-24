# -*- coding: utf-8 -*-
"""Shared leakage-controlled KNN + SHAP workflow for Figures 9-12.

The workflow retains all numerical arrays in memory. The public figure scripts
save figures only; they do not export raw features, SHAP matrices, hold-out
predictions, split identifiers or CSV/Excel result tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import shap
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qmixcv_pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TRAIN_SIZE,
    FINAL_TUNING_N_SPLITS,
    FINAL_TUNING_N_REPEATS,
    QMixRegressor,
    load_raw_data,
    make_repeated_cv_split_list,
    make_target_strata,
)

FEATURE_ENG = [
    "Water Content (%)",
    "Dry Density (g/cm³)",
    "Specific Gravity",
    "Gravel 2-5 mm (%)",
    "Coarse Sand 0.5-2 mm (%)",
    "Medium Sand 0.25-0.5 mm (%)",
    "Fine Sand 0.075-0.25 mm (%)",
    "Silt 0.005-0.075 mm (%)",
    "Clay <0.005 mm (%)",
]
TARGET_ENG = {"内摩擦角": "Internal friction angle", "粘聚力": "Cohesion"}


def load_target_raw(path: str, target_name: str):
    df = load_raw_data(path)
    cur = df.loc[df[target_name].notna(), FEATURE_COLUMNS + [target_name]].copy()
    return (
        cur[FEATURE_COLUMNS].to_numpy(dtype=float),
        cur[target_name].to_numpy(dtype=float),
    )


def split_development_test(X, y):
    strata = make_target_strata(y, q=5)
    return train_test_split(
        X,
        y,
        train_size=TRAIN_SIZE,
        stratify=strata,
        random_state=RANDOM_STATE,
    )


def knn_grid(target_name: str):
    grid = {
        "knn_weights": ["uniform", "distance"],
        "knn_p": [1, 2],
    }
    if target_name == "粘聚力":
        grid.update({
            "mi_k": [4, 5, 6, 7],
            "knn_n_neighbors": [2, 3, 4, 5, 6],
        })
    else:
        grid["knn_n_neighbors"] = [3, 4, 5, 6, 7, 8]
    return grid


def fit_selected_knn(X_dev, y_dev, target_name: str):
    """Select KNN using repeated 10 x 5 CV on the 70% development set only."""
    cv_splits = make_repeated_cv_split_list(
        X_dev,
        y_dev,
        n_splits=FINAL_TUNING_N_SPLITS,
        n_repeats=FINAL_TUNING_N_REPEATS,
        seed_base=RANDOM_STATE + 70000,
    )
    estimator = QMixRegressor(
        model_name="KNN",
        target_name=target_name,
        random_state=RANDOM_STATE,
    )
    search = GridSearchCV(
        estimator=estimator,
        param_grid=knn_grid(target_name),
        scoring="r2",
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_dev, y_dev)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def normalize_shap_values(values):
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError("Expected a single-output regression SHAP result.")
        values = values[0]
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    return values


def compute_shap_bundle(
    data_path: str,
    target_name: str,
    background_size: int = 50,
    nsamples="auto",
):
    """
    Train the selected KNN on the 70% development data and explain the untouched
    30% independent hold-out observations. No numerical arrays are written to
    disk by this function.
    """
    np.random.seed(RANDOM_STATE)
    X, y = load_target_raw(data_path, target_name)
    X_dev, X_test, y_dev, y_test = split_development_test(X, y)

    model, best_params, best_cv = fit_selected_knn(X_dev, y_dev, target_name)
    test_pred = model.predict(X_test)
    test_r2 = float(r2_score(y_test, test_pred))

    # Kernel SHAP is evaluated in the original nine-feature space after applying
    # only the common preprocessing learned from development data. The fitted
    # QMixRegressor applies its downstream transformations internally.
    X_dev_explain = model.common_preprocessor_.transform(X_dev)
    X_test_explain = model.common_preprocessor_.transform(X_test)

    bg_n = max(2, min(int(background_size), len(X_dev_explain)))
    background = shap.kmeans(X_dev_explain, bg_n)
    explainer = shap.KernelExplainer(model.predict, background.data)
    shap_values = normalize_shap_values(
        explainer.shap_values(X_test_explain, nsamples=nsamples)
    )

    return {
        "model": model,
        "best_params": best_params,
        "best_cv_r2": best_cv,
        "test_r2": test_r2,
        "X_test": X_test_explain,
        "y_test": y_test,
        "test_pred": test_pred,
        "shap_values": shap_values,
        "feature_names": FEATURE_ENG,
    }
