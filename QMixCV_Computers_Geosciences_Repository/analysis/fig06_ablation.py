# -*- coding: utf-8 -*-
"""
Figure 6: leakage-controlled ablation study
===========================================

This script evaluates four schemes on the 70% development set only:
    1) Baseline
    2) Preprocessing-only
    3) Mixup-only
    4) Complete Q-Mix-CV

The independent 30% hold-out set is created once and is NOT used in the
ablation analysis. All learned preprocessing is fitted inside each CV training
fold. Negative R² values are retained without truncation.

Ablation definitions
--------------------
Baseline:
    fold-specific median imputation + learner-required scaling only.
Preprocessing-only:
    median imputation + 1st/99th percentile clipping + target-specific
    processing, but no local Mixup.
Mixup-only:
    median imputation + KNN-constrained local Mixup, but no clipping or
    target-specific processing.
Q-Mix-CV:
    median imputation + clipping + local Mixup + target-specific processing.

For cohesion, target-specific processing follows the manuscript: mutual-
information feature screening and log1p target transformation. For internal
friction angle, a Gaussian quantile transformation is used. Model settings are
kept fixed across the four schemes for a given target/model so that the
ablation isolates the processing strategy rather than hyperparameter retuning.

Outputs
-------
Only the figure files are written to disk. Fold-level and summary metrics are
kept in memory and printed/used for plotting; no CSV/Excel result tables are
exported by the public script.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")

# Make the repository src/ directory importable when this file is run directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qmixcv_pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    RANDOM_STATE,
    TRAIN_SIZE,
    Q_LOW,
    Q_HIGH,
    MIXUP_ALPHA,
    MIXUP_K,
    AUG_RATIO,
    apply_local_mixup,
    make_target_strata,
    load_raw_data,
)

try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten
    from tensorflow.keras.regularizers import l2
except Exception as exc:  # pragma: no cover
    tf = None
    K = None
    _TF_IMPORT_ERROR = exc
else:
    _TF_IMPORT_ERROR = None


MODEL_ORDER = ["KNN", "RF", "GBR", "1D-CNN"]
STRATEGY_ORDER = ["Baseline", "Preprocessing-only", "Mixup-only", "Q-Mix-CV"]
TARGET_LABEL = {"内摩擦角": "Internal friction angle", "粘聚力": "Cohesion"}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def load_target_data(path: str, target_name: str):
    """Load one target using the repository-wide CSV/XLSX alias handling."""
    df = load_raw_data(path)
    cur = df.loc[df[target_name].notna(), FEATURE_COLUMNS + [target_name]].copy()
    X = cur[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = cur[target_name].to_numpy(dtype=float)
    return X, y


def development_split(X, y):
    """Create the same 70/30 development/independent split logic as the main code."""
    strata = make_target_strata(y, q=5)
    return train_test_split(
        X,
        y,
        train_size=TRAIN_SIZE,
        stratify=strata,
        random_state=RANDOM_STATE,
    )


def make_cv_splits(X, y, n_splits=5, seed=RANDOM_STATE):
    strata = make_target_strata(y, q=5)
    if strata is not None and pd.Series(strata).value_counts().min() >= n_splits:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(X, strata))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(X))


class AblationRegressor(BaseEstimator, RegressorMixin):
    """Fold-local estimator used only for the ablation experiment."""

    def __init__(
        self,
        model_name="KNN",
        target_name="粘聚力",
        strategy="Q-Mix-CV",
        mi_k=6,
        knn_n_neighbors=4,
        knn_weights="distance",
        knn_p=1,
        random_state=RANDOM_STATE,
    ):
        self.model_name = model_name
        self.target_name = target_name
        self.strategy = strategy
        self.mi_k = mi_k
        self.knn_n_neighbors = knn_n_neighbors
        self.knn_weights = knn_weights
        self.knn_p = knn_p
        self.random_state = random_state

    @property
    def use_clipping(self):
        return self.strategy in {"Preprocessing-only", "Q-Mix-CV"}

    @property
    def use_mixup(self):
        return self.strategy in {"Mixup-only", "Q-Mix-CV"}

    @property
    def use_target_processing(self):
        return self.strategy in {"Preprocessing-only", "Q-Mix-CV"}

    def _fit_common(self, X):
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(np.asarray(X, dtype=float))
        if self.use_clipping:
            self.lower_ = np.quantile(X_imp, Q_LOW, axis=0)
            self.upper_ = np.quantile(X_imp, Q_HIGH, axis=0)
            X_imp = np.clip(X_imp, self.lower_, self.upper_)
        else:
            self.lower_ = self.upper_ = None
        return X_imp

    def _transform_common(self, X):
        X_imp = self.imputer_.transform(np.asarray(X, dtype=float))
        if self.use_clipping:
            X_imp = np.clip(X_imp, self.lower_, self.upper_)
        return X_imp

    def _fit_target_processing(self, X, y):
        if not self.use_target_processing:
            self.target_transformer_ = None
            return X

        if self.target_name == "粘聚力":
            k_eff = min(int(self.mi_k), X.shape[1])

            def mi_score(Xi, yi):
                return mutual_info_regression(Xi, yi, random_state=self.random_state)

            self.target_transformer_ = SelectKBest(score_func=mi_score, k=k_eff)
            return self.target_transformer_.fit_transform(X, y)

        self.target_transformer_ = QuantileTransformer(
            n_quantiles=min(100, len(X)),
            output_distribution="normal",
            random_state=self.random_state,
        )
        return self.target_transformer_.fit_transform(X)

    def _transform_target_processing(self, X):
        if self.target_transformer_ is None:
            return X
        return self.target_transformer_.transform(X)

    def _fit_model_scaler(self, X):
        # KNN and CNN require scale control regardless of ablation strategy; this
        # is treated as learner-specific numerical scaling, not as the proposed
        # target-specific preprocessing component.
        if self.model_name in {"KNN", "1D-CNN"}:
            self.model_scaler_ = StandardScaler()
            return self.model_scaler_.fit_transform(X)
        self.model_scaler_ = None
        return X

    def _transform_model_scaler(self, X):
        return X if self.model_scaler_ is None else self.model_scaler_.transform(X)

    def _transform_y(self, y):
        y = np.asarray(y, dtype=float).ravel()
        if self.use_target_processing and self.target_name == "粘聚力":
            if np.any(y < -1.0):
                raise ValueError("log1p requires cohesion > -1.")
            return np.log1p(y)
        return y

    def _inverse_y(self, pred):
        pred = np.asarray(pred, dtype=float).ravel()
        if self.use_target_processing and self.target_name == "粘聚力":
            return np.expm1(pred)
        return pred

    def _build_model(self, n_features):
        if self.model_name == "KNN":
            return KNeighborsRegressor(
                n_neighbors=int(self.knn_n_neighbors),
                weights=self.knn_weights,
                p=int(self.knn_p),
            )
        if self.model_name == "RF":
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=1,
                random_state=int(self.random_state),
                n_jobs=-1,
            )
        if self.model_name == "GBR":
            return GradientBoostingRegressor(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                random_state=int(self.random_state),
            )
        if self.model_name == "1D-CNN":
            if tf is None:
                raise RuntimeError(f"TensorFlow is required for 1D-CNN: {_TF_IMPORT_ERROR}")
            K.clear_session()
            set_seed(int(self.random_state))
            model = Sequential([
                Conv1D(
                    32,
                    min(3, n_features),
                    activation="relu",
                    padding="same",
                    kernel_regularizer=l2(1e-4),
                    input_shape=(n_features, 1),
                ),
                Flatten(),
                Dense(64, activation="relu", kernel_regularizer=l2(1e-4)),
                Dropout(0.20),
                Dense(32, activation="relu"),
                Dense(1),
            ])
            model.compile(optimizer="adam", loss="mse")
            return model
        raise ValueError(self.model_name)

    def fit(self, X, y):
        set_seed(int(self.random_state))
        X_clean = self._fit_common(X)
        y = np.asarray(y, dtype=float).ravel()

        if self.use_mixup:
            X_fit, y_fit = apply_local_mixup(
                X_clean,
                y,
                alpha=MIXUP_ALPHA,
                aug_ratio=AUG_RATIO,
                k_neighbors=MIXUP_K,
                random_state=self.random_state,
            )
        else:
            X_fit, y_fit = X_clean, y

        X_target = self._fit_target_processing(X_fit, y_fit)
        X_model = self._fit_model_scaler(X_target)
        y_model = self._transform_y(y_fit)

        self.model_ = self._build_model(X_model.shape[1])
        if self.model_name == "1D-CNN":
            es = EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)
            self.model_.fit(
                X_model.reshape(-1, X_model.shape[1], 1),
                y_model,
                epochs=300,
                batch_size=16,
                validation_split=0.30,
                callbacks=[es],
                verbose=0,
                shuffle=True,
            )
        else:
            self.model_.fit(X_model, y_model)
        return self

    def predict(self, X):
        X_clean = self._transform_common(X)
        X_target = self._transform_target_processing(X_clean)
        X_model = self._transform_model_scaler(X_target)
        if self.model_name == "1D-CNN":
            pred = self.model_.predict(
                X_model.reshape(-1, X_model.shape[1], 1), verbose=0
            ).ravel()
        else:
            pred = self.model_.predict(X_model)
        return self._inverse_y(pred)


def evaluate_target(data_path: str, target_name: str, n_splits: int = 5, model_order=None):
    X, y = load_target_data(data_path, target_name)
    X_dev, _X_test, y_dev, _y_test = development_split(X, y)
    cv_splits = make_cv_splits(X_dev, y_dev, n_splits=n_splits)

    rows = []
    active_models = MODEL_ORDER if model_order is None else list(model_order)
    for model_name in active_models:
        for strategy in STRATEGY_ORDER:
            fold_scores = []
            for fold_no, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
                est = AblationRegressor(
                    model_name=model_name,
                    target_name=target_name,
                    strategy=strategy,
                    # Keep the same fixed learner settings across strategies.
                    mi_k=6,
                    knn_n_neighbors=4,
                    knn_weights="distance",
                    knn_p=1,
                    random_state=RANDOM_STATE + fold_no,
                )
                try:
                    est.fit(X_dev[tr_idx], y_dev[tr_idx])
                    pred = est.predict(X_dev[va_idx])
                    score = float(r2_score(y_dev[va_idx], pred))
                    fold_scores.append(score)
                    rows.append({
                        "Target": TARGET_LABEL[target_name],
                        "Model": model_name,
                        "Strategy": strategy,
                        "Fold": fold_no,
                        "R2": score,
                    })
                finally:
                    del est
                    if K is not None:
                        K.clear_session()
                    gc.collect()
            print(
                f"{TARGET_LABEL[target_name]:>24s} | {model_name:>6s} | "
                f"{strategy:>18s} | mean CV R2={np.mean(fold_scores):.4f}"
            )
    return pd.DataFrame(rows)


def make_summary(fold_df: pd.DataFrame):
    return (
        fold_df.groupby(["Target", "Model", "Strategy"], as_index=False)
        .agg(Mean_R2=("R2", "mean"), SD_R2=("R2", "std"), N_folds=("R2", "count"))
    )


def plot_summary(summary: pd.DataFrame, output_dir: Path, model_order=None):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "svg.fonttype": "none",
    })

    active_models = MODEL_ORDER if model_order is None else list(model_order)
    targets = ["Internal friction angle", "Cohesion"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    x = np.arange(len(active_models), dtype=float)
    width = 0.19

    for ax, target in zip(axes, targets):
        sub = summary[summary["Target"] == target]
        for j, strategy in enumerate(STRATEGY_ORDER):
            values = []
            for model in active_models:
                row = sub[(sub["Model"] == model) & (sub["Strategy"] == strategy)]
                values.append(float(row["Mean_R2"].iloc[0]))
            ax.bar(x + (j - 1.5) * width, values, width=width, label=strategy,
                   edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(active_models)
        ax.set_title(target)
        ax.set_xlabel("Model")
        ax.axhline(0, linewidth=0.6)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)

    axes[0].set_ylabel(r"Mean cross-validation $R^2$")
    axes[0].text(-0.12, 1.03, "(a)", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.12, 1.03, "(b)", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(output_dir / "Fig06_Ablation_CV_R2.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / "Fig06_Ablation_CV_R2.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the final Excel dataset.")
    parser.add_argument("--output", default=str(REPO_ROOT / "results" / "ablation"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=MODEL_ORDER,
        help="Models to evaluate. Default: all four manuscript models.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for target in TARGET_COLUMNS:
        all_rows.append(evaluate_target(args.data, target, n_splits=args.folds, model_order=args.models))

    fold_df = pd.concat(all_rows, ignore_index=True)
    summary = make_summary(fold_df)
    plot_summary(summary, output_dir, model_order=args.models)
    print(f"\nSaved ablation figure files to: {output_dir}")
    print("No fold-level or summary CSV/Excel tables were written by the public script.")


if __name__ == "__main__":
    main()
