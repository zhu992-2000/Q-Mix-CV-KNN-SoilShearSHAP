# -*- coding: utf-8 -*-
"""
Figure 5: PCA and t-SNE comparison of original and locally augmented samples
============================================================================

This public-repository version follows the manuscript data-separation rule:

1. Create a fixed 70% development / 30% independent hold-out split BEFORE any
   data-dependent preprocessing.
2. Use the 70% development subset only for Fig. 5.
3. Fit median imputation and 1st/99th percentile clipping on the development
   subset only.
4. Generate synthetic predictor vectors using the same KNN-constrained local
   Mixup rule and default parameters used by Q-Mix-CV (K=5 non-self
   neighbours, alpha=0.4, synthetic/original ratio=3).
5. Fit StandardScaler, PCA and t-SNE only to the combined development-set
   original and synthetic samples used for this descriptive visualization.

The independent 30% hold-out set is never augmented and is not plotted.

Notes
-----
- Figure 5 is a descriptive feature-space diagnostic; it is not used for model
  selection or independent-test evaluation.
- The synthetic feature vectors produced here match the feature-generation
  step of Q-Mix-CV. No target values are required because target interpolation
  does not affect the generated predictor vectors.

Outputs
-------
results/fig05/Fig05_PCA_tSNE.png
results/fig05/Fig05_PCA_tSNE.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]

# Manuscript/public-repository constants. Kept local so Fig. 5 can be run
# without importing TensorFlow through the main modelling pipeline.
FEATURE_COLUMNS = [
    "含水量", "密度", "土粒比重",
    "5~2", "2~0.5", "0.5~0.25",
    "0.25~0.075", "0.075~0.005", "<0.005",
]
TRAIN_SIZE = 0.70
RANDOM_STATE = 42
Q_LOW = 0.01
Q_HIGH = 0.99
MIXUP_K = 5
MIXUP_ALPHA = 0.4
AUG_RATIO = 3


class FoldPreprocessor:
    """Median imputation and 1st/99th percentile clipping fitted on development data only."""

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
        X = np.asarray(X, dtype=float)
        X_imp = self.imputer_.transform(X)
        return np.clip(X_imp, self.lower_, self.upper_)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------
def set_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })


# Colours retained from the author's original plotting script.
COLOR_ORIG_MAIN = "#377eb8"
COLOR_ORIG_EDGE = "#cccccc"
COLOR_AUG_MAIN = "#FDBF6F"
COLOR_AUG_EDGE = "#ECDCB1"


def load_features(path: str) -> np.ndarray:
    """Load the nine predictors without fitting any data-dependent transform."""
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, header=0)

    df.columns = df.columns.astype(str).str.strip()

    # Support both the original Chinese headers and the public English schema.
    aliases = {
        "water_content": "含水量",
        "dry_density": "密度",
        "specific_gravity": "土粒比重",
        "gravel_2_5_mm": "5~2",
        "coarse_sand_0_5_2_mm": "2~0.5",
        "medium_sand_0_25_0_5_mm": "0.5~0.25",
        "fine_sand_0_075_0_25_mm": "0.25~0.075",
        "silt_0_005_0_075_mm": "0.075~0.005",
        "clay_lt_0_005_mm": "<0.005",
    }
    for alias, canonical in aliases.items():
        if canonical not in df.columns and alias in df.columns:
            df = df.rename(columns={alias: canonical})

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    return df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def local_mixup_features(
    X: np.ndarray,
    alpha: float = MIXUP_ALPHA,
    aug_ratio: int = AUG_RATIO,
    k_neighbors: int = MIXUP_K,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Generate predictor vectors using the Q-Mix-CV local-neighbour rule."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n < 3:
        raise ValueError("At least three development samples are required.")

    # Neighbour search follows the main pipeline: standardized distances,
    # interpolation in the clipped predictor space.
    distance_scaler = StandardScaler()
    X_dist = distance_scaler.fit_transform(X)

    k_eff = min(int(k_neighbors), n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1)
    nn.fit(X_dist)
    indices = nn.kneighbors(X_dist, return_distance=False)

    rng = np.random.default_rng(int(random_state))
    synthetic_parts = []
    for _ in range(int(aug_ratio)):
        lam = rng.beta(float(alpha), float(alpha), size=n).reshape(-1, 1)
        neighbour_pos = rng.integers(1, k_eff + 1, size=n)
        partner_idx = indices[np.arange(n), neighbour_pos]
        X_mix = lam * X + (1.0 - lam) * X[partner_idx]
        synthetic_parts.append(X_mix)

    return np.vstack(synthetic_parts)


def draw_spheres(ax, x, y, color_main, color_edge, size, alpha, zorder, label):
    """Retain the author's two-layer sphere-like scatter appearance."""
    ax.scatter(
        x,
        y,
        s=size,
        c=color_main,
        edgecolors=color_edge,
        linewidth=0.3,
        alpha=alpha,
        marker="o",
        label=label,
        zorder=zorder,
    )

    offset = ScaledTranslation(-1.2 / 72.0, 1.2 / 72.0, ax.figure.dpi_scale_trans)
    ax.scatter(
        x,
        y,
        s=size / 6.0,
        c="white",
        edgecolors="none",
        marker="o",
        transform=ax.transData + offset,
        alpha=alpha + (1.0 - alpha) * 0.5,
        zorder=zorder + 0.1,
    )


def render_panel(ax, original, augmented, title, xlabel, ylabel):
    draw_spheres(
        ax,
        augmented[:, 0],
        augmented[:, 1],
        COLOR_AUG_MAIN,
        COLOR_AUG_EDGE,
        size=24,
        alpha=0.65,
        zorder=2,
        label="Augmented",
    )
    draw_spheres(
        ax,
        original[:, 0],
        original[:, 1],
        COLOR_ORIG_MAIN,
        COLOR_ORIG_EDGE,
        size=34,
        alpha=0.92,
        zorder=4,
        label="Original",
    )

    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.25, zorder=0)

    handles = [
        Line2D(
            [0], [0], marker="o", color="w", label="Original",
            markerfacecolor=COLOR_ORIG_MAIN, markeredgecolor=COLOR_ORIG_EDGE,
            markeredgewidth=0.5, markersize=7,
        ),
        Line2D(
            [0], [0], marker="o", color="w", label="Augmented",
            markerfacecolor=COLOR_AUG_MAIN, markeredgecolor=COLOR_AUG_EDGE,
            markeredgewidth=0.5, markersize=6,
        ),
    ]
    ax.legend(handles=handles, frameon=True, fancybox=False, edgecolor="black")


def generate_figure(data_path: str, output_dir: str) -> None:
    set_publication_style()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    X_raw = load_features(data_path)

    # Manuscript-consistent independent hold-out: 70% development / 30% test.
    # This descriptive figure uses only the development subset; the hold-out
    # observations are deliberately excluded from preprocessing and plotting.
    row_idx = np.arange(len(X_raw))
    dev_idx, _test_idx = train_test_split(
        row_idx,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    X_dev_raw = X_raw[dev_idx]

    # Fit data-dependent cleaning on development data only.
    preprocessor = FoldPreprocessor(q_low=Q_LOW, q_high=Q_HIGH)
    X_dev = preprocessor.fit_transform(X_dev_raw)

    # Generate only synthetic samples; original development observations remain
    # unchanged in the comparison.
    X_syn = local_mixup_features(
        X_dev,
        alpha=MIXUP_ALPHA,
        aug_ratio=AUG_RATIO,
        k_neighbors=MIXUP_K,
        random_state=RANDOM_STATE,
    )

    X_combined = np.vstack([X_dev, X_syn])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    variance_ratio = pca.explained_variance_ratio_

    # t-SNE
    perplexity = min(30, max(5, len(X_combined) - 1))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=RANDOM_STATE,
        init="pca",
        learning_rate="auto",
    )
    X_tsne = tsne.fit_transform(X_scaled)

    n_orig = len(X_dev)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)

    render_panel(
        axes[0],
        X_pca[:n_orig],
        X_pca[n_orig:],
        "(a) PCA projection",
        f"PC1 ({variance_ratio[0]:.1%})",
        f"PC2 ({variance_ratio[1]:.1%})",
    )
    render_panel(
        axes[1],
        X_tsne[:n_orig],
        X_tsne[n_orig:],
        "(b) t-SNE visualization",
        "t-SNE dimension 1",
        "t-SNE dimension 2",
    )

    fig.savefig(output / "Fig05_PCA_tSNE.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output / "Fig05_PCA_tSNE.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved Fig. 5 figure files to: {output}")
    print(f"Development observations plotted: {n_orig}")
    print(f"Synthetic observations plotted: {len(X_syn)}")
    print("Independent hold-out observations plotted: 0")


def main():
    parser = argparse.ArgumentParser(description="Reproduce Fig. 5 PCA/t-SNE diagnostic.")
    parser.add_argument(
        "--data",
        default=str(REPO_ROOT / "data" / "example_synthetic.csv"),
        help="CSV/XLSX data file. Defaults to the public synthetic example.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "results" / "fig05"),
        help="Output directory.",
    )
    args = parser.parse_args()
    generate_figure(args.data, args.output_dir)


if __name__ == "__main__":
    main()
