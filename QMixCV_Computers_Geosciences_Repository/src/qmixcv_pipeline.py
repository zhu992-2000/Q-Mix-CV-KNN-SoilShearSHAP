# -*- coding: utf-8 -*-
"""
Leakage-controlled Q-Mix-CV public reproducibility workflow
===========================================================

The public workflow implements the manuscript analysis while deliberately
avoiding export of sample-level or fold-level numerical result tables.

Design
------
1. Split each target dataset into 70% development data and 30% independent
   test data before any data-dependent preprocessing.
2. Use only the 70% development set for model development.
3. Evaluate RF, GBR, KNN and 1D-CNN using the same outer 10-repeat x 5-fold CV
   partitions.
4. Tune hyperparameters only inside each outer-training fold by inner 5-fold CV.
5. Fit median imputation, 1st/99th percentile clipping, local Mixup,
   target-specific processing and model scaling only on the corresponding
   training data.
6. Pool out-of-fold predictions in memory to calculate one score per repeat,
   then compute mean, SD, 95% CI and paired model-comparison statistics.
7. Select final hyperparameters using development data only, refit on the full
   70% development set, and evaluate the independent 30% test set once.

Privacy / public-release rule
-----------------------------
The 10 x 5 validation algorithm is fully retained in source code, but this
public version does NOT write raw observations, split identifiers, OOF
predictions, independent-test predictions, fold tables, CV tables or Excel/CSV
result files to disk. Numerical summaries are printed to the console only.
The supplied synthetic dataset is for installation/workflow testing and cannot
reproduce manuscript numerical results.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import sys
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# Native-library stability settings are defined before NumPy/TensorFlow load.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, t, wilcoxon
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten
    from tensorflow.keras.regularizers import l2
except Exception as exc:  # permits KNN/RF/GBR utilities to be imported without TF
    tf = None
    K = None
    Sequential = None
    EarlyStopping = None
    Conv1D = Dense = Dropout = Flatten = None
    l2 = None
    _TF_IMPORT_ERROR = exc
else:
    _TF_IMPORT_ERROR = None
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass

warnings.filterwarnings("ignore")

# =============================================================================
# 0. Configuration
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = os.environ.get("QMIX_DATA_PATH", str(REPO_ROOT / "data" / "example_synthetic.csv"))

FEATURE_COLUMNS = [
    "含水量", "密度", "土粒比重",
    "5~2", "2~0.5", "0.5~0.25",
    "0.25~0.075", "0.075~0.005", "<0.005",
]
TARGET_COLUMNS = ["内摩擦角", "粘聚力"]
_ALL_MODEL_NAMES = ["RF", "GBR", "KNN", "1D-CNN"]
_model_env = os.environ.get("QMIX_MODELS", "").strip()
if _model_env:
    MODEL_NAMES = [m.strip() for m in _model_env.split(",") if m.strip()]
    invalid = [m for m in MODEL_NAMES if m not in _ALL_MODEL_NAMES]
    if invalid:
        raise ValueError(f"Unsupported QMIX_MODELS entries: {invalid}")
else:
    MODEL_NAMES = _ALL_MODEL_NAMES.copy()

COLUMN_ALIASES = {
    "water_content": "含水量",
    "dry_density": "密度",
    "specific_gravity": "土粒比重",
    "gravel_2_5_mm": "5~2",
    "coarse_sand_0_5_2_mm": "2~0.5",
    "medium_sand_0_25_0_5_mm": "0.5~0.25",
    "fine_sand_0_075_0_25_mm": "0.25~0.075",
    "silt_0_005_0_075_mm": "0.075~0.005",
    "clay_lt_0_005_mm": "<0.005",
    "friction_angle": "内摩擦角",
    "cohesion": "粘聚力",
    "干密度": "密度",
    "黏聚力": "粘聚力",
    "摩擦角": "内摩擦角",
    "2-5": "5~2", "2–5": "5~2",
    "0.5-2": "2~0.5", "0.5–2": "2~0.5",
    "0.25-0.5": "0.5~0.25", "0.25–0.5": "0.5~0.25",
    "0.075-0.25": "0.25~0.075", "0.075–0.25": "0.25~0.075",
    "0.005-0.075": "0.075~0.005", "0.005–0.075": "0.075~0.005",
}

# Explicit independent hold-out: always 70/30.
TRAIN_SIZE = 0.70
RANDOM_STATE = 42

# Manuscript validation design.
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 10
INNER_N_SPLITS = 5

# Cleaning / augmentation.
Q_LOW = 0.01
Q_HIGH = 0.99
MIXUP_K = 5
MIXUP_ALPHA = 0.4
AUG_RATIO = 3

# Hyperparameter grid: full for manuscript analysis; compact only for debugging.
GRID_PROFILE = os.environ.get("QMIX_GRID_PROFILE", "full").strip().lower()

# Final tuning uses development data only; independent test remains untouched.
FINAL_TUNING_N_SPLITS = 5
FINAL_TUNING_N_REPEATS = 10
FINAL_PARAM_SELECTION = "full_train_gridsearch"

# Optional fast diagnostic run. Never use DEBUG_MODE for manuscript numbers.
DEBUG_MODE = os.environ.get("QMIX_DEBUG", "0").strip().lower() in {"1", "true", "yes"}


# =============================================================================
# 1. Utilities and data loading
# =============================================================================
def set_global_seed(seed: int) -> None:
    np.random.seed(int(seed))
    if tf is not None:
        try:
            tf.keras.utils.set_random_seed(int(seed))
        except Exception:
            tf.random.set_seed(int(seed))


def cleanup_tensorflow() -> None:
    if K is not None:
        try:
            K.clear_session()
        except Exception:
            pass
    gc.collect()


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def json_params(params):
    cleaned = {}
    for k, v in params.items():
        if isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        cleaned[k] = v
    return json.dumps(cleaned, ensure_ascii=False, sort_keys=True)


def load_raw_data(path: str):
    """Read required variables only; do not fit preprocessing here."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(p, header=0)
    else:
        raise ValueError("Supported data formats are .csv, .xlsx and .xls")

    df.columns = [str(c).strip() for c in df.columns]
    rename_map = {
        old: new for old, new in COLUMN_ALIASES.items()
        if old in df.columns and new not in df.columns
    }
    if rename_map:
        df = df.rename(columns=rename_map)

    required = FEATURE_COLUMNS + TARGET_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nExisting columns: {list(df.columns)}")

    out = df[required].apply(pd.to_numeric, errors="coerce").copy()
    print(f"Loaded {len(out)} rows from: {p}")
    if len(out) != 301:
        print("NOTE: the manuscript dataset contains 301 observations; the current file has " f"{len(out)} rows. This is expected for the synthetic example.")
    return out


def make_target_strata(y, q=5):
    """Quantile bins used only to balance continuous-target splits."""
    y_series = pd.Series(np.asarray(y, dtype=float).ravel())
    for q_try in range(min(int(q), len(y_series)), 1, -1):
        try:
            strata = pd.qcut(y_series, q=q_try, labels=False, duplicates="drop")
            counts = strata.value_counts(dropna=False)
            if not strata.isna().any() and len(counts) >= 2 and counts.min() >= 2:
                return strata.to_numpy(dtype=int)
        except Exception:
            pass
    return None


def make_inner_cv_splits(X, y, n_splits=5, seed=RANDOM_STATE):
    strata = make_target_strata(y, q=5)
    if strata is not None:
        min_count = int(pd.Series(strata).value_counts().min())
        n_eff = min(int(n_splits), min_count)
        if n_eff >= 2:
            return list(StratifiedKFold(n_splits=n_eff, shuffle=True, random_state=int(seed)).split(X, strata))
    return list(KFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed)).split(X))


def make_repeated_cv_split_list(X, y, n_splits, n_repeats, seed_base):
    """Deterministic repeated target-stratified CV splits."""
    strata = make_target_strata(y, q=5)
    splits = []
    for repeat in range(1, int(n_repeats) + 1):
        seed = int(seed_base) + repeat * 1009
        if strata is not None and pd.Series(strata).value_counts().min() >= int(n_splits):
            splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=seed)
            splits.extend(list(splitter.split(X, strata)))
        else:
            splitter = KFold(n_splits=int(n_splits), shuffle=True, random_state=seed)
            splits.extend(list(splitter.split(X)))
    return splits


def iter_outer_splits(X, y):
    """Yield the same 10 x 5 outer folds for all candidate models."""
    strata = make_target_strata(y, q=5)
    for repeat in range(1, OUTER_N_REPEATS + 1):
        seed = RANDOM_STATE + repeat * 1009
        if strata is not None and pd.Series(strata).value_counts().min() >= OUTER_N_SPLITS:
            splitter = StratifiedKFold(n_splits=OUTER_N_SPLITS, shuffle=True, random_state=seed)
            split_iter = splitter.split(X, strata)
        else:
            splitter = KFold(n_splits=OUTER_N_SPLITS, shuffle=True, random_state=seed)
            split_iter = splitter.split(X)
        for fold, (tr_idx, va_idx) in enumerate(split_iter, start=1):
            yield repeat, fold, tr_idx, va_idx


# =============================================================================
# 2. Fold-specific preprocessing
# =============================================================================
class FoldPreprocessor:
    """Median imputation + 1st/99th percentile clipping fitted on train only."""

    def __init__(self, q_low=Q_LOW, q_high=Q_HIGH):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X)
        self.lower_ = np.quantile(X_imp, self.q_low, axis=0)
        self.upper_ = np.quantile(X_imp, self.q_high, axis=0)
        return self

    def transform(self, X):
        X_imp = self.imputer_.transform(np.asarray(X, dtype=float))
        return np.clip(X_imp, self.lower_, self.upper_)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# =============================================================================
# 3. KNN-constrained local Mixup
# =============================================================================
def apply_local_mixup(
    X, y, alpha=MIXUP_ALPHA, aug_ratio=AUG_RATIO,
    k_neighbors=MIXUP_K, random_state=RANDOM_STATE,
):
    """Generate local Mixup samples from the current training data only."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if int(aug_ratio) <= 0:
        return X.copy(), y.copy()
    if len(X) < 3:
        raise ValueError("At least three training samples are required for local Mixup.")

    dist_scaler = StandardScaler()
    X_dist = dist_scaler.fit_transform(X)
    k_eff = min(int(k_neighbors), len(X) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1)
    nn.fit(X_dist)
    indices = nn.kneighbors(X_dist, return_distance=False)

    rng = np.random.default_rng(int(random_state))
    X_parts, y_parts = [X], [y]
    for _ in range(int(aug_ratio)):
        lam = rng.beta(float(alpha), float(alpha), size=len(X)).reshape(-1, 1)
        neighbour_pos = rng.integers(1, k_eff + 1, size=len(X))
        partner_idx = indices[np.arange(len(X)), neighbour_pos]
        X_parts.append(lam * X + (1.0 - lam) * X[partner_idx])
        y_parts.append(lam.ravel() * y + (1.0 - lam.ravel()) * y[partner_idx])
    return np.vstack(X_parts), np.concatenate(y_parts)


# =============================================================================
# 4. Leakage-controlled estimator
# =============================================================================
class QMixRegressor(BaseEstimator, RegressorMixin):
    """scikit-learn compatible estimator with fold-local Q-Mix-CV processing."""

    def __init__(
        self,
        model_name="KNN",
        target_name="粘聚力",
        q_low=Q_LOW,
        q_high=Q_HIGH,
        mixup_k=MIXUP_K,
        mixup_alpha=MIXUP_ALPHA,
        aug_ratio=AUG_RATIO,
        mi_k=6,
        knn_n_neighbors=5,
        knn_weights="distance",
        knn_p=2,
        rf_n_estimators=300,
        rf_max_depth=15,
        rf_min_samples_leaf=1,
        gbr_n_estimators=200,
        gbr_learning_rate=0.05,
        gbr_max_depth=5,
        cnn_filters=32,
        cnn_kernel_size=3,
        cnn_dense_units=64,
        cnn_dropout=0.20,
        cnn_l2=1e-4,
        cnn_epochs=300,
        cnn_batch_size=16,
        cnn_patience=25,
        random_state=RANDOM_STATE,
    ):
        self.model_name = model_name
        self.target_name = target_name
        self.q_low = q_low
        self.q_high = q_high
        self.mixup_k = mixup_k
        self.mixup_alpha = mixup_alpha
        self.aug_ratio = aug_ratio
        self.mi_k = mi_k
        self.knn_n_neighbors = knn_n_neighbors
        self.knn_weights = knn_weights
        self.knn_p = knn_p
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.gbr_n_estimators = gbr_n_estimators
        self.gbr_learning_rate = gbr_learning_rate
        self.gbr_max_depth = gbr_max_depth
        self.cnn_filters = cnn_filters
        self.cnn_kernel_size = cnn_kernel_size
        self.cnn_dense_units = cnn_dense_units
        self.cnn_dropout = cnn_dropout
        self.cnn_l2 = cnn_l2
        self.cnn_epochs = cnn_epochs
        self.cnn_batch_size = cnn_batch_size
        self.cnn_patience = cnn_patience
        self.random_state = random_state

    def _is_cohesion(self):
        return self.target_name == "粘聚力"

    def _fit_target_specific_X(self, X, y_original):
        if self._is_cohesion():
            k_eff = min(int(self.mi_k), X.shape[1])
            def mi_score(Xi, yi):
                return mutual_info_regression(Xi, yi, random_state=int(self.random_state))
            self.target_x_transformer_ = SelectKBest(score_func=mi_score, k=k_eff)
            return self.target_x_transformer_.fit_transform(X, y_original)

        self.target_x_transformer_ = QuantileTransformer(
            n_quantiles=min(100, len(X)),
            output_distribution="normal",
            random_state=int(self.random_state),
        )
        return self.target_x_transformer_.fit_transform(X)

    def _transform_target_specific_X(self, X):
        return self.target_x_transformer_.transform(X)

    def _transform_y_for_training(self, y):
        y = np.asarray(y, dtype=float).ravel()
        if self._is_cohesion():
            if np.any(y < -1.0):
                raise ValueError("log1p target transform requires cohesion > -1.")
            return np.log1p(y)
        return y

    def _inverse_transform_y(self, pred):
        pred = np.asarray(pred, dtype=float).ravel()
        return np.expm1(pred) if self._is_cohesion() else pred

    def _fit_model_scaler(self, X):
        if self.model_name in {"KNN", "1D-CNN"}:
            self.model_scaler_ = StandardScaler()
            return self.model_scaler_.fit_transform(X)
        self.model_scaler_ = None
        return X

    def _transform_model_scaler(self, X):
        return X if self.model_scaler_ is None else self.model_scaler_.transform(X)

    def _build_model(self, n_features):
        if self.model_name == "KNN":
            return KNeighborsRegressor(
                n_neighbors=int(self.knn_n_neighbors),
                weights=self.knn_weights,
                p=int(self.knn_p),
            )
        if self.model_name == "RF":
            return RandomForestRegressor(
                n_estimators=int(self.rf_n_estimators),
                max_depth=self.rf_max_depth,
                min_samples_leaf=int(self.rf_min_samples_leaf),
                random_state=int(self.random_state),
                n_jobs=-1,
            )
        if self.model_name == "GBR":
            return GradientBoostingRegressor(
                n_estimators=int(self.gbr_n_estimators),
                learning_rate=float(self.gbr_learning_rate),
                max_depth=int(self.gbr_max_depth),
                random_state=int(self.random_state),
            )
        if self.model_name == "1D-CNN":
            if tf is None:
                raise RuntimeError(
                    "TensorFlow is required for the 1D-CNN workflow. "
                    f"Original import error: {_TF_IMPORT_ERROR}"
                )
            cleanup_tensorflow()
            set_global_seed(int(self.random_state))
            model = Sequential([
                Conv1D(
                    filters=int(self.cnn_filters),
                    kernel_size=min(int(self.cnn_kernel_size), n_features),
                    activation="relu",
                    kernel_regularizer=l2(float(self.cnn_l2)),
                    input_shape=(n_features, 1),
                ),
                Flatten(),
                Dense(int(self.cnn_dense_units), activation="relu", kernel_regularizer=l2(float(self.cnn_l2))),
                Dropout(float(self.cnn_dropout)),
                Dense(32, activation="relu"),
                Dense(1),
            ])
            model.compile(optimizer="adam", loss="mse")
            return model
        raise ValueError(f"Unsupported model_name: {self.model_name}")

    def fit(self, X, y):
        set_global_seed(int(self.random_state))
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        # Every learned step is fitted on the current training data only.
        self.common_preprocessor_ = FoldPreprocessor(self.q_low, self.q_high)
        X_clean = self.common_preprocessor_.fit_transform(X)
        X_aug, y_aug = apply_local_mixup(
            X_clean, y,
            alpha=self.mixup_alpha,
            aug_ratio=self.aug_ratio,
            k_neighbors=self.mixup_k,
            random_state=self.random_state,
        )
        X_target = self._fit_target_specific_X(X_aug, y_aug)
        X_model = self._fit_model_scaler(X_target)
        y_model = self._transform_y_for_training(y_aug)

        self.model_ = self._build_model(X_model.shape[1])
        if self.model_name == "1D-CNN":
            # This 70/30 split is internal to the current training fold and is
            # used only for early stopping; it never touches outer validation or
            # independent-test observations.
            rng = np.random.default_rng(int(self.random_state))
            perm = rng.permutation(len(X_model))
            X_model = X_model[perm]
            y_model = y_model[perm]
            es = EarlyStopping(
                monitor="val_loss",
                patience=int(self.cnn_patience),
                restore_best_weights=True,
            )
            self.model_.fit(
                X_model.reshape(-1, X_model.shape[1], 1),
                y_model,
                epochs=int(self.cnn_epochs),
                batch_size=int(self.cnn_batch_size),
                validation_split=0.30,
                callbacks=[es],
                verbose=0,
                shuffle=True,
            )
        else:
            self.model_.fit(X_model, y_model)
        return self

    def predict(self, X):
        X_clean = self.common_preprocessor_.transform(np.asarray(X, dtype=float))
        X_target = self._transform_target_specific_X(X_clean)
        X_model = self._transform_model_scaler(X_target)
        if self.model_name == "1D-CNN":
            pred_t = self.model_.predict(
                X_model.reshape(-1, X_model.shape[1], 1), verbose=0
            ).ravel()
        else:
            pred_t = self.model_.predict(X_model)
        return self._inverse_transform_y(pred_t)


# =============================================================================
# 5. Hyperparameter grids and stable search
# =============================================================================
def get_parameter_grid(model_name, target_name):
    if GRID_PROFILE not in {"full", "compact"}:
        raise ValueError("QMIX_GRID_PROFILE must be 'full' or 'compact'.")

    if GRID_PROFILE == "compact":
        if model_name == "KNN":
            grid = {
                "knn_n_neighbors": [3, 5, 7],
                "knn_weights": ["uniform", "distance"],
                "knn_p": [1, 2],
            }
            if target_name == "粘聚力":
                grid["mi_k"] = [5, 6]
            return grid
        if model_name == "RF":
            grid = {
                "rf_n_estimators": [300],
                "rf_max_depth": [10, 15, None],
                "rf_min_samples_leaf": [1, 2],
            }
            if target_name == "粘聚力":
                grid["mi_k"] = [5, 6]
            return grid
        if model_name == "GBR":
            grid = {
                "gbr_n_estimators": [150, 250],
                "gbr_learning_rate": [0.05, 0.10],
                "gbr_max_depth": [3, 5],
            }
            if target_name == "粘聚力":
                grid["mi_k"] = [5, 6]
            return grid
        if model_name == "1D-CNN":
            grid = {"cnn_filters": [16, 32], "cnn_dropout": [0.10, 0.20]}
            if target_name == "粘聚力":
                grid["mi_k"] = [5, 6]
            return grid

    if model_name == "KNN":
        grid = {"knn_weights": ["uniform", "distance"], "knn_p": [1, 2]}
        if target_name == "粘聚力":
            grid.update({"mi_k": [4, 5, 6, 7], "knn_n_neighbors": [2, 3, 4, 5, 6]})
        else:
            grid["knn_n_neighbors"] = [3, 4, 5, 6, 7, 8]
        return grid
    if model_name == "RF":
        grid = {
            "rf_n_estimators": [200, 300, 500],
            "rf_max_depth": [10, 15, None],
            "rf_min_samples_leaf": [1, 2],
        }
        if target_name == "粘聚力":
            grid["mi_k"] = [4, 5, 6, 7]
        return grid
    if model_name == "GBR":
        grid = {
            "gbr_n_estimators": [100, 200, 300],
            "gbr_learning_rate": [0.03, 0.05, 0.10],
            "gbr_max_depth": [3, 5],
        }
        if target_name == "粘聚力":
            grid["mi_k"] = [4, 5, 6, 7]
        return grid
    if model_name == "1D-CNN":
        grid = {"cnn_filters": [16, 32], "cnn_dropout": [0.10, 0.20]}
        if target_name == "粘聚力":
            grid["mi_k"] = [4, 5, 6, 7]
        return grid
    raise ValueError(model_name)


def manual_cnn_grid_search(estimator, param_grid, X, y, cv_splits):
    """GridSearchCV-equivalent loop with TensorFlow cleanup after every fit."""
    if tf is None:
        raise RuntimeError(f"TensorFlow is required for 1D-CNN: {_TF_IMPORT_ERROR}")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    rows = []
    for params in ParameterGrid(param_grid):
        split_scores = []
        for tr_idx, va_idx in cv_splits:
            est = None
            try:
                est = clone(estimator).set_params(**params)
                est.fit(X[tr_idx], y[tr_idx])
                split_scores.append(float(r2_score(y[va_idx], est.predict(X[va_idx]))))
            finally:
                if est is not None:
                    del est
                cleanup_tensorflow()
        rows.append((params, float(np.mean(split_scores)), float(np.std(split_scores, ddof=1)) if len(split_scores) > 1 else 0.0))

    best_idx = int(np.argmax([r[1] for r in rows]))
    best_params, best_score, best_sd = rows[best_idx]
    best_estimator = clone(estimator).set_params(**best_params)
    best_estimator.fit(X, y)
    return {
        "best_estimator": best_estimator,
        "best_params": best_params,
        "best_score": best_score,
        "best_score_sd": best_sd,
    }


def stable_grid_search(estimator, param_grid, X, y, cv_splits, model_name):
    if model_name == "1D-CNN":
        return manual_cnn_grid_search(estimator, param_grid, X, y, cv_splits)

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="r2",
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X, y)
    best_idx = int(search.best_index_)
    result = {
        "best_estimator": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": float(search.best_score_),
        "best_score_sd": float(search.cv_results_["std_test_score"][best_idx]),
    }
    return result


# =============================================================================
# 6. Statistical helpers
# =============================================================================
def mean_sd_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = float(np.mean(values)) if n else np.nan
    sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
    if n > 1:
        alpha = 1.0 - confidence
        crit = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))
        half = crit * sd / np.sqrt(n)
        return mean, sd, mean - half, mean + half, n
    return mean, sd, np.nan, np.nan, n


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_pos, idx in enumerate(order):
        adjusted = min(1.0, (m - rank_pos) * p[idx])
        running_max = max(running_max, adjusted)
        adjusted_sorted[rank_pos] = running_max
    out = np.empty(m, dtype=float)
    for rank_pos, idx in enumerate(order):
        out[idx] = adjusted_sorted[rank_pos]
    return out


def rank_biserial_paired(a, b, higher_is_better=True):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = (a - b) if higher_is_better else (b - a)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d), method="average")
    w_pos = float(np.sum(ranks[d > 0]))
    w_neg = float(np.sum(ranks[d < 0]))
    denom = w_pos + w_neg
    return 0.0 if denom == 0 else (w_pos - w_neg) / denom


def run_statistical_tests(repeat_df, target_name):
    friedman_rows, pairwise_rows = [], []
    for metric in ["R2", "RMSE", "MAE"]:
        higher_is_better = metric == "R2"
        pivot = repeat_df.pivot(index="Repeat", columns="Model", values=metric)
        pivot = pivot.reindex(columns=MODEL_NAMES).dropna()
        if len(pivot) >= 2 and len(MODEL_NAMES) >= 3:
            stat, p_value = friedmanchisquare(*[pivot[m].to_numpy() for m in MODEL_NAMES])
        else:
            stat, p_value = np.nan, np.nan
        friedman_rows.append({
            "Target": target_name,
            "Metric": metric,
            "Friedman_chi2": float(stat) if np.isfinite(stat) else np.nan,
            "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
            "N_repetitions": int(len(pivot)),
        })

        temp_rows, raw_p = [], []
        for model_a, model_b in combinations(MODEL_NAMES, 2):
            pair = pivot[[model_a, model_b]].dropna()
            a, b = pair[model_a].to_numpy(), pair[model_b].to_numpy()
            if len(a) == 0 or np.allclose(a, b):
                w_stat, p_pair = 0.0, 1.0
            else:
                try:
                    w_stat, p_pair = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto")
                    w_stat, p_pair = float(w_stat), float(p_pair)
                except ValueError:
                    w_stat, p_pair = 0.0, 1.0
            raw_p.append(p_pair)
            temp_rows.append({
                "Target": target_name,
                "Metric": metric,
                "Model_A": model_a,
                "Model_B": model_b,
                "Wilcoxon_W": w_stat,
                "p_raw": p_pair,
                "rank_biserial_A_vs_B": rank_biserial_paired(a, b, higher_is_better),
            })
        for row, p_adj in zip(temp_rows, holm_adjust(raw_p)):
            row["p_Holm"] = float(p_adj)
            row["Significant_Holm_0.05"] = bool(p_adj < 0.05)
            pairwise_rows.append(row)
    return pd.DataFrame(friedman_rows), pd.DataFrame(pairwise_rows)


# =============================================================================
# 7. Nested repeated CV (in memory; no result-table export)
# =============================================================================
def nested_repeated_cv_for_target(X_dev, y_dev, target_name):
    fold_metric_rows = []
    selection_rows = []
    # OOF values are retained in memory only because repeat-level R2 must be
    # calculated from pooled predictions rather than averaged fold-level R2.
    oof = defaultdict(lambda: {"y_true": [], "y_pred": []})

    outer_splits = list(iter_outer_splits(X_dev, y_dev))
    if DEBUG_MODE:
        outer_splits = outer_splits[:2]
        print("DEBUG_MODE=True: only the first two outer folds are evaluated.")

    for outer_no, (repeat, fold, tr_idx, va_idx) in enumerate(outer_splits, start=1):
        print(f"\n[{target_name}] Outer {outer_no}/{len(outer_splits)} (repeat={repeat}, fold={fold})")
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_va, y_va = X_dev[va_idx], y_dev[va_idx]
        inner_seed = RANDOM_STATE + repeat * 1009 + fold * 97
        inner_splits = make_inner_cv_splits(X_tr, y_tr, INNER_N_SPLITS, inner_seed)

        for model_name in MODEL_NAMES:
            print(f"  tuning/evaluating {model_name} ...")
            estimator = QMixRegressor(
                model_name=model_name,
                target_name=target_name,
                mixup_k=MIXUP_K,
                mixup_alpha=MIXUP_ALPHA,
                aug_ratio=AUG_RATIO,
                random_state=RANDOM_STATE,
            )
            search_result = best_estimator = None
            try:
                search_result = stable_grid_search(
                    estimator,
                    get_parameter_grid(model_name, target_name),
                    X_tr,
                    y_tr,
                    inner_splits,
                    model_name,
                )
                best_estimator = search_result["best_estimator"]
                pred = np.asarray(best_estimator.predict(X_va), dtype=float).ravel()
                m = regression_metrics(y_va, pred)
                fold_metric_rows.append({
                    "Target": target_name,
                    "Repeat": repeat,
                    "Fold": fold,
                    "Model": model_name,
                    "R2": m["R2"],
                    "RMSE": m["RMSE"],
                    "MAE": m["MAE"],
                    "Inner_best_R2": float(search_result["best_score"]),
                    "Best_params": json_params(search_result["best_params"]),
                })
                selection_rows.append({
                    "Target": target_name,
                    "Repeat": repeat,
                    "Fold": fold,
                    "Model": model_name,
                    "Inner_best_R2": float(search_result["best_score"]),
                    "Best_params": json_params(search_result["best_params"]),
                })
                oof[(repeat, model_name)]["y_true"].append(np.asarray(y_va, dtype=float))
                oof[(repeat, model_name)]["y_pred"].append(pred)
                print(f"    R2={m['R2']:.4f}, RMSE={m['RMSE']:.4f}, MAE={m['MAE']:.4f}")
            finally:
                if best_estimator is not None:
                    del best_estimator
                if search_result is not None:
                    del search_result
                del estimator
                cleanup_tensorflow() if model_name == "1D-CNN" else gc.collect()

    fold_df = pd.DataFrame(fold_metric_rows)
    selection_df = pd.DataFrame(selection_rows)
    expected_jobs = len(outer_splits) * len(MODEL_NAMES)
    if len(fold_df) != expected_jobs:
        raise RuntimeError(f"Nested CV incomplete for {target_name}: {len(fold_df)}/{expected_jobs} jobs completed.")

    repeat_rows = []
    for (repeat, model_name), bundle in oof.items():
        y_true = np.concatenate(bundle["y_true"])
        y_pred = np.concatenate(bundle["y_pred"])
        m = regression_metrics(y_true, y_pred)
        repeat_rows.append({
            "Target": target_name,
            "Repeat": int(repeat),
            "Model": model_name,
            "R2": m["R2"],
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
        })
    repeat_df = pd.DataFrame(repeat_rows)

    summary_rows = []
    for model_name in MODEL_NAMES:
        gm = repeat_df[repeat_df["Model"] == model_name]
        for metric in ["R2", "RMSE", "MAE"]:
            mean, sd, lo, hi, n = mean_sd_ci(gm[metric].to_numpy())
            summary_rows.append({
                "Target": target_name,
                "Model": model_name,
                "Metric": metric,
                "N_repetitions": n,
                "Mean": mean,
                "SD": sd,
                "CI95_low": lo,
                "CI95_high": hi,
            })
    summary_df = pd.DataFrame(summary_rows)
    friedman_df, wilcoxon_df = run_statistical_tests(repeat_df, target_name)

    return {
        "fold_metrics": fold_df,
        "repeat_metrics": repeat_df,
        "cv_summary": summary_df,
        "hyperparameter_selections": selection_df,
        "friedman": friedman_df,
        "wilcoxon_holm": wilcoxon_df,
    }


# =============================================================================
# 8. Final development-set tuning and independent test evaluation
# =============================================================================
def choose_final_params(selection_df, model_name):
    """Fallback: choose the most frequently selected inner-CV configuration."""
    g = selection_df[selection_df["Model"] == model_name].copy()
    if g.empty:
        return {}
    counts = Counter(g["Best_params"].tolist())
    max_count = max(counts.values())
    candidates = [p for p, c in counts.items() if c == max_count]
    if len(candidates) > 1:
        chosen_json = (
            g[g["Best_params"].isin(candidates)]
            .groupby("Best_params")["Inner_best_R2"]
            .mean()
            .idxmax()
        )
    else:
        chosen_json = candidates[0]
    return json.loads(chosen_json)


def final_independent_test(X_dev, y_dev, X_test, y_test, target_name, selection_df):
    summary_rows = []
    for model_name in MODEL_NAMES:
        print(f"[{target_name}] final tuning/evaluation {model_name} ...")
        base_estimator = QMixRegressor(
            model_name=model_name,
            target_name=target_name,
            mixup_k=MIXUP_K,
            mixup_alpha=MIXUP_ALPHA,
            aug_ratio=AUG_RATIO,
            random_state=RANDOM_STATE,
        )
        final_estimator = search_result = None
        try:
            if FINAL_PARAM_SELECTION == "full_train_gridsearch":
                final_splits = 2 if DEBUG_MODE else FINAL_TUNING_N_SPLITS
                final_repeats = 1 if DEBUG_MODE else FINAL_TUNING_N_REPEATS
                final_cv = make_repeated_cv_split_list(
                    X_dev,
                    y_dev,
                    final_splits,
                    final_repeats,
                    RANDOM_STATE + 70000,
                )
                search_result = stable_grid_search(
                    base_estimator,
                    get_parameter_grid(model_name, target_name),
                    X_dev,
                    y_dev,
                    final_cv,
                    model_name,
                )
                final_estimator = search_result["best_estimator"]
                final_params = search_result["best_params"]
                final_cv_r2 = float(search_result["best_score"])
                final_cv_sd = float(search_result["best_score_sd"])
                selection_rule = f"{final_repeats}x{final_splits}-fold repeated CV on complete development set"
            elif FINAL_PARAM_SELECTION == "mode_from_nested":
                final_params = choose_final_params(selection_df, model_name)
                final_estimator = clone(base_estimator).set_params(**final_params)
                final_estimator.fit(X_dev, y_dev)
                final_cv_r2 = np.nan
                final_cv_sd = np.nan
                selection_rule = "mode of inner-CV selections across outer folds"
            else:
                raise ValueError("Unsupported FINAL_PARAM_SELECTION")

            pred = np.asarray(final_estimator.predict(X_test), dtype=float).ravel()
            m = regression_metrics(y_test, pred)
            summary_rows.append({
                "Target": target_name,
                "Model": model_name,
                "FinalTrainingCV_R2_mean": final_cv_r2,
                "FinalTrainingCV_R2_SD": final_cv_sd,
                "Test_R2": m["R2"],
                "Test_RMSE": m["RMSE"],
                "Test_MAE": m["MAE"],
                "Final_params": json_params(final_params),
                "Param_selection_rule": selection_rule,
            })
            print(f"  final {model_name}: Test R2={m['R2']:.4f}, RMSE={m['RMSE']:.4f}, MAE={m['MAE']:.4f}")
        finally:
            if final_estimator is not None:
                del final_estimator
            if search_result is not None:
                del search_result
            del base_estimator
            cleanup_tensorflow() if model_name == "1D-CNN" else gc.collect()
    return pd.DataFrame(summary_rows)


# =============================================================================
# 9. One target and console reporting
# =============================================================================
def run_target(df_raw, target_name):
    print("\n" + "=" * 88)
    print(f"TARGET: {target_name}")
    print("=" * 88)

    df = df_raw.dropna(subset=[target_name]).copy()
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[target_name].to_numpy(dtype=float)
    strata = make_target_strata(y, q=5)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=strata,
    )
    print(f"Samples: total={len(y)}, development={len(y_dev)}, independent_test={len(y_test)}")

    results = nested_repeated_cv_for_target(X_dev, y_dev, target_name)
    final_summary = final_independent_test(
        X_dev, y_dev, X_test, y_test, target_name, results["hyperparameter_selections"]
    )

    print("\nRepeated-CV summary (console only):")
    print(results["cv_summary"].to_string(index=False))
    print("\nIndependent-test summary (console only):")
    print(final_summary.to_string(index=False))
    return results, final_summary


def environment_summary():
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "scipy": __import__("scipy").__version__,
        "tensorflow": None if tf is None else tf.__version__,
        "train_size": TRAIN_SIZE,
        "outer_cv": f"{OUTER_N_REPEATS}x{OUTER_N_SPLITS}",
        "inner_cv": INNER_N_SPLITS,
        "mixup_k_nonself": MIXUP_K,
        "mixup_alpha": MIXUP_ALPHA,
        "augmentation_ratio": AUG_RATIO,
        "grid_profile": GRID_PROFILE,
    }


def main():
    set_global_seed(RANDOM_STATE)
    print("Environment / analysis settings:")
    for k, v in environment_summary().items():
        print(f"  {k}: {v}")

    df_master = load_raw_data(DATA_PATH)
    all_cv, all_test = [], []
    for target in TARGET_COLUMNS:
        results, final_test = run_target(df_master, target)
        all_cv.append(results["cv_summary"])
        all_test.append(final_test)

    print("\n" + "*" * 88)
    print("COMPLETED — no numerical result tables were written to disk.")
    if DEBUG_MODE:
        print("DEBUG_MODE was used; only a reduced diagnostic subset of the validation workflow was executed.")
    else:
        print("The 10-repeat x 5-fold validation was executed in memory.")
    print("*" * 88)
    return pd.concat(all_cv, ignore_index=True), pd.concat(all_test, ignore_index=True)


if __name__ == "__main__":
    main()
