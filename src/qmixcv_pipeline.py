# -*- coding: utf-8 -*-
"""Q-Mix-CV core pipeline (public, self-contained).

Pipeline
--------
1. 70/30 development / hold-out split created before any data-dependent step.
2. Training-fold-only quantile clipping of the non-compositional variables
   (w, rho, Gs); particle-size fractions are never clipped.
3. Standardisation, optional class-balanced feature weighting and a Ridge
   "direction" coordinate.
4. KNN-constrained local (band) Mixup.
5. KNN / RF / GBR / 1D-CNN regressors.

Experiments
-----------
* ``run_repeated_holdout``  - repeated 70/30 hold-outs
* ``run_ablation``          - eight processing groups
* ``run_input_comparison``  - 9 / 13 / 14 / ILR input representations
* ``run_grouped_cv``        - source-grouped cross-validation

All numerical summaries are printed to the console; nothing is written to disk.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Feature sets and locked parameters
# --------------------------------------------------------------------------- #
PHYS = ["w", "rho", "Gs"]
FINE = ["g5_2", "g2_05", "g05_025", "g025_0075", "g0075_0005", "g_0005"]
COARSE = ["g200", "g200_60", "g60_20", "g20_5"]
FEATURES14 = PHYS + FINE + ["P5"] + COARSE
FEATURES9 = PHYS + FINE
FEATURES13 = PHYS + FINE + COARSE
TARGETS = ["c", "phi"]

CONFIG = {
    "c": dict(clip=1.5, transform="sqrt", metric="balanced", ratio=1.0, alpha=2.0,
              local_K=10, quantiles=(0.2, 0.8), ridge_alpha=1.0, direction_weight=1.0,
              knn=(6, 1, "distance")),
    "phi": dict(clip=0.2, transform="raw", metric="equal", ratio=3.0, alpha=1.0,
                local_K=20, quantiles=(0.25, 0.75), ridge_alpha=3.0, direction_weight=1.6,
                knn=(3, 1, "distance")),
}

KNN_GRID = [(k, p, w) for k in list(range(2, 21)) + [25, 30, 40, 80]
            for p in (1, 2) for w in ("uniform", "distance")]
RF_GRID = [(n, d, l, f) for n in (120, 240) for d in (None, 5, 10)
           for l in (1, 3) for f in (0.7, 1.0)]
GBR_GRID = [(n, r, d, l) for n in (120, 240) for r in (0.05, 0.1)
            for d in (2, 3) for l in (1, 3)]
CNN_GRID = [(8, 0.01, e) for e in (60, 160, 300)] + [(16, 0.01, e) for e in (60, 300)]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path):
    """Read a CSV/XLSX containing FEATURES14 + c + phi (+ optional source_id)."""
    path = str(path)
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    missing = [c for c in FEATURES14 + TARGETS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df.copy()
    for c in FEATURES14 + TARGETS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=FEATURES14 + TARGETS).reset_index(drop=True)
    if "source_id" not in df.columns:
        if "source_file" in df.columns:
            df["source_id"] = df["source_file"].astype(str).str.replace(".xlsx", "", regex=False)
        else:
            df["source_id"] = "Source_01"
    return df


def split_70_30(df, seed, test_size=0.30):
    """Dynamic split: never hard-codes 129/55, so any dataset size works."""
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
    return np.sort(tr), np.sort(te)


def describe(df):
    print("\n=== Dataset ===")
    print(f"records: {len(df)}   sources: {df.source_id.nunique()}")
    for t in TARGETS:
        v = df[t]
        print(f"  {t:4s} min {v.min():7.2f}  median {v.median():7.2f}  max {v.max():7.2f}  mean {v.mean():7.2f}")
    s = df[FINE + COARSE].sum(axis=1)
    print(f"  fraction sum range: {s.min():.6f} .. {s.max():.6f}")
    print(f"  max |P5 - sum(coarse)| = {np.abs(df['P5'] - df[COARSE].sum(axis=1)).max():.3e}")


# --------------------------------------------------------------------------- #
# Transformation / geometry
# --------------------------------------------------------------------------- #
def fwd(y, cfg):
    return np.sqrt(y) if cfg["transform"] == "sqrt" else y


def inv(y, cfg):
    return y ** 2 if cfg["transform"] == "sqrt" else y


def weights_for(n_features, n_mid):
    """Balanced weights, generalised from the 14-input setting."""
    tail = max(n_features - 3 - n_mid, 0)
    return np.array([n_features / 9] * 3 + [n_features / 18] * n_mid
                    + [n_features / 15] * tail)


def fit_geometry(X, y, cfg, n_mid=6):
    bounds = None
    if cfg.get("clip"):
        bounds = np.percentile(X, [cfg["clip"], 100 - cfg["clip"]], axis=0)
    Y = X.copy()
    if bounds is not None:
        Y[:, :3] = np.clip(X[:, :3], bounds[0][:3], bounds[1][:3])
    scaler = StandardScaler().fit(Y)
    Z = scaler.transform(Y)
    W = weights_for(X.shape[1], n_mid) if cfg.get("metric") == "balanced" else None
    if W is not None:
        Z = Z * W
    if cfg.get("direction_weight", 0) > 0:
        ridge = Ridge(alpha=cfg.get("ridge_alpha", 1.0)).fit(Z, fwd(y, cfg))
        spread = max(float(np.std(ridge.predict(Z))), 1e-12)
    else:
        ridge, spread = None, None
    return dict(bounds=bounds, scaler=scaler, ridge=ridge, spread=spread, W=W)


def encode(X, g, cfg, p5_index=None, coarse=None):
    Y = X.copy()
    if g["bounds"] is not None:
        lo, hi = g["bounds"][0][:3], g["bounds"][1][:3]
        Y[:, :3] = np.clip(X[:, :3], lo, hi)
    if p5_index is not None and coarse is not None:
        Y[:, p5_index] = Y[:, coarse].sum(axis=1)
    Z = g["scaler"].transform(Y)
    if g["W"] is not None:
        Z = Z * g["W"]
    if g["ridge"] is None:
        return Z
    return np.column_stack([Z, cfg["direction_weight"] * g["ridge"].predict(Z) / g["spread"]])


def neighbour_order(Z):
    D = cdist(Z, Z, metric="cityblock")
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :-1]


def augment(X, y, cfg, seed, order, pool="band_local"):
    """Local Mixup with a selectable partner pool.

    pool='band_local'   target band + nearest neighbours (Q-Mix-CV)
    pool='band_random'  target band, random partner (ablation)
    pool='global'       any training record (ablation)
    """
    if cfg.get("ratio", 0) <= 0:
        return X, y
    if pool == "global":
        pools = [np.arange(len(y))] * len(y)
    else:
        cuts = np.quantile(y, cfg["quantiles"])
        bands = np.searchsorted(cuts, y, side="right")
        if pool == "band_random":
            pools = [np.flatnonzero(bands == bands[i]) for i in range(len(y))]
        else:
            pools = [row[bands[row] == bands[i]][: cfg["local_K"]] for i, row in enumerate(order)]
    valid = np.flatnonzero([len(p) for p in pools])
    if len(valid) == 0:
        return X, y
    rng = np.random.default_rng(seed)
    m = int(np.ceil(len(y) * cfg["ratio"]))
    src = rng.choice(valid, size=m)
    lam = rng.beta(cfg["alpha"], cfg["alpha"], m)
    partners = np.array([rng.choice(pools[i]) for i in src])
    A = lam[:, None] * X[src] + (1 - lam[:, None]) * X[partners]
    b = lam * y[src] + (1 - lam) * y[partners]
    return np.vstack([X, A]), np.r_[y, b]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def grids_for(model):
    return {"KNN": KNN_GRID, "RF": RF_GRID, "GBR": GBR_GRID, "1D-CNN": CNN_GRID}[model]


def fit_predict(model, params, train, y, test, seed):
    if model == "KNN":
        k, p, w = params
        m = KNeighborsRegressor(n_neighbors=min(k, len(train)), p=p, weights=w,
                                algorithm="brute", n_jobs=1).fit(train, y)
        return m.predict(test)
    if model == "RF":
        n, d, l, f = params
        m = RandomForestRegressor(n_estimators=n, max_depth=d, min_samples_leaf=l,
                                  max_features=f, random_state=seed, n_jobs=1).fit(train, y)
        return m.predict(test)
    if model == "GBR":
        n, r, d, l = params
        m = GradientBoostingRegressor(n_estimators=n, learning_rate=r, max_depth=d,
                                      min_samples_leaf=l, random_state=seed).fit(train, y)
        return m.predict(test)
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten
    filters, _, epochs = params
    m = Sequential([
        Conv1D(filters, 3, activation="relu", padding="same", input_shape=(1, train.shape[1])),
        Flatten(), Dense(32, activation="relu"), Dropout(0.1), Dense(1),
    ])
    m.compile(optimizer="adam", loss="mse")
    m.fit(train[:, None, :], y, epochs=epochs, verbose=0)
    return m.predict(test[:, None, :]).ravel()


def metrics(y, p):
    return dict(R2=float(r2_score(y, p)),
                RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAE=float(mean_absolute_error(y, p)))


# --------------------------------------------------------------------------- #
# One hold-out
# --------------------------------------------------------------------------- #
def _score_holdout(X, y, tr, te, cfg, model="KNN", params=None, seed=20261201,
                   n_mid=6, p5=None, coarse=None, pool="band_local"):
    params = params if params is not None else cfg["knn"]
    g = fit_geometry(X[tr], y[tr], cfg, n_mid=n_mid)
    Ztr = encode(X[tr], g, cfg, p5, coarse)
    A, b = augment(X[tr], y[tr], cfg, seed, neighbour_order(Ztr), pool=pool)
    ZA = encode(A, g, cfg, p5, coarse)
    Zte = encode(X[te], g, cfg, p5, coarse)
    p = fit_predict(model, params, ZA, fwd(b, cfg), Zte, seed)
    return metrics(y[te], inv(p, cfg))


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def run_repeated_holdout(df, repeats=20, seed_base=2026112001, models=("KNN", "RF", "GBR")):
    rows = []
    for i in range(repeats):
        seed = seed_base + i
        tr, te = split_70_30(df, seed)
        for target in TARGETS:
            cfg = CONFIG[target]
            X = df[FEATURES14].to_numpy(float)
            y = df[target].to_numpy(float)
            for model in models:
                params = {"KNN": cfg["knn"], "RF": (240, None, 1, 0.7),
                          "GBR": (240, 0.05, 3, 1), "1D-CNN": (8, 0.01, 160)}[model]
                try:
                    r = _score_holdout(X, y, tr, te, cfg, model, params, seed, p5=9, coarse=list(range(10, 14)))
                    r.update(repeat=i + 1, target=target, model=model)
                    rows.append(r)
                except Exception as exc:
                    print(f"  skipped {model}/{target}/repeat {i+1}: {exc}")
    out = pd.DataFrame(rows)
    if not out.empty:
        print("\n=== Repeated 70/30 hold-outs (mean ± SD) ===")
        print(out.groupby(["target", "model"])[["R2", "RMSE", "MAE"]]
              .agg(["mean", "std"]).round(4).to_string())
    return out


def run_ablation(df, repeats=20, seed_base=2026112001):
    """Eight groups (KNN); each isolates one processing component."""
    rows = []
    X = df[FEATURES14].to_numpy(float)
    for i in range(repeats):
        seed = seed_base + i
        tr, te = split_70_30(df, seed)
        for target in TARGETS:
            base = dict(CONFIG[target])
            y = df[target].to_numpy(float)
            variants = {
                "NoAug": dict(cfg=dict(base, ratio=0.0), pool="band_local"),
                "Global": dict(cfg=base, pool="global"),
                "RandomPool": dict(cfg=base, pool="band_random"),
                "Local": dict(cfg=base, pool="band_local"),
                "NoClip": dict(cfg=dict(base, clip=0), pool="band_local"),
                "NoRidge": dict(cfg=dict(base, direction_weight=0.0), pool="band_local"),
                "NoSqrt": dict(cfg=dict(base, transform="raw"), pool="band_local"),
                "Full": dict(cfg=base, pool="band_local"),
            }
            for name, v in variants.items():
                try:
                    r = _score_holdout(X, y, tr, te, v["cfg"], "KNN", base["knn"], seed,
                                       p5=9, coarse=list(range(10, 14)), pool=v["pool"])
                    r.update(repeat=i + 1, target=target, group=name)
                    rows.append(r)
                except Exception as exc:
                    print(f"  skipped {name}/{target}/repeat {i+1}: {exc}")
    out = pd.DataFrame(rows)
    if not out.empty:
        print("\n=== Ablation (KNN, mean ± SD R²) ===")
        print(out.groupby(["target", "group"]).R2.agg(["mean", "std"]).round(4).to_string())
    return out


def _ilr(comp):
    comp = np.asarray(comp, float)
    comp = comp / comp.sum(axis=1, keepdims=True)
    logc = np.log(comp)
    clr = logc - logc.mean(axis=1, keepdims=True)
    D = comp.shape[1]
    V = np.zeros((D, D - 1))
    for i in range(1, D):
        V[:i, i - 1] = 1 / np.sqrt(i * (i + 1))
        V[i, i - 1] = -i / np.sqrt(i * (i + 1))
    return clr @ V


def run_input_comparison(df, repeats=20, seed_base=2026112001):
    comp = np.where(df[FINE + COARSE].to_numpy(float) <= 0, 0.005,
                    df[FINE + COARSE].to_numpy(float))
    reps = {
        "9": dict(X=df[FEATURES9].to_numpy(float), n_mid=6, p5=None, coarse=None),
        "13": dict(X=df[FEATURES13].to_numpy(float), n_mid=6, p5=None, coarse=None),
        "14": dict(X=df[FEATURES14].to_numpy(float), n_mid=6, p5=9, coarse=list(range(10, 14))),
        "ILR": dict(X=np.column_stack([df[PHYS].to_numpy(float), _ilr(comp)]), n_mid=9, p5=None, coarse=None),
    }
    rows = []
    for i in range(repeats):
        seed = seed_base + i
        tr, te = split_70_30(df, seed)
        for target in TARGETS:
            cfg = CONFIG[target]
            y = df[target].to_numpy(float)
            for name, r in reps.items():
                try:
                    m = _score_holdout(r["X"], y, tr, te, cfg, "KNN", cfg["knn"], seed,
                                       n_mid=r["n_mid"], p5=r["p5"], coarse=r["coarse"])
                    m.update(repeat=i + 1, target=target, rep=name)
                    rows.append(m)
                except Exception as exc:
                    print(f"  skipped {name}/{target}/repeat {i+1}: {exc}")
    out = pd.DataFrame(rows)
    if not out.empty:
        print("\n=== Input representation (KNN, mean ± SD R²) ===")
        print(out.groupby(["target", "rep"]).R2.agg(["mean", "std"]).round(4).to_string())
    return out


def run_grouped_cv(df, n_splits=5, seed=20261201):
    """GroupKFold on source_id; falls back to KFold if there are too few sources."""
    X = df[FEATURES14].to_numpy(float)
    rows = []
    n_src = df.source_id.nunique()
    for target in TARGETS:
        cfg = CONFIG[target]
        y = df[target].to_numpy(float)
        if n_src >= n_splits:
            splitter = GroupKFold(n_splits=n_splits)
            groups = df.source_id.to_numpy()
        else:
            print(f"  {target}: only {n_src} sources -> KFold fallback")
            splitter = KFold(n_splits=min(n_splits, len(df)), shuffle=True, random_state=seed)
            groups = None
        for f, (tr, te) in enumerate(splitter.split(X, y, groups)):
            try:
                m = _score_holdout(X, y, tr, te, cfg, "KNN", cfg["knn"], seed + f, p5=9, coarse=list(range(10, 14)))
                m.update(target=target, fold=f + 1)
                rows.append(m)
            except Exception as exc:
                print(f"  skipped fold {f+1}/{target}: {exc}")
    out = pd.DataFrame(rows)
    if not out.empty:
        print("\n=== Source-grouped CV (KNN) ===")
        print(out.groupby("target")[["R2", "RMSE", "MAE"]].agg(["mean", "std"]).round(4).to_string())
    return out
