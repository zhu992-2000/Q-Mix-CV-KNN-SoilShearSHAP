# -*- coding: utf-8 -*-
"""
Figures 11-12: single-variable SHAP dependence plots.

The script uses the same leakage-controlled Q-Mix-CV KNN workflow as the global
SHAP script. Dependence plots display model-based SHAP associations for the
independent 30% hold-out observations. No interaction-feature color is used.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shap_common import TARGET_ENG, compute_shap_bundle


def set_style():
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
        "axes.linewidth": 0.8,
        "svg.fonttype": "none",
    })


def safe_stem(name: str):
    return (
        name.replace("/", "_")
        .replace(" ", "_")
        .replace("<", "lt")
        .replace("%", "pct")
        .replace("³", "3")
    )


def draw_panel(ax, x, y, feature_name, target_label):
    # Preserve the user's requested single-color spherical visual treatment,
    # while avoiding a second interaction variable/colorbar.
    ax.scatter(x, y, s=18, alpha=0.82, edgecolors="0.75", linewidth=0.3)
    ax.axhline(0.0, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.set_xlabel(feature_name)
    ax.set_ylabel(f"SHAP value for {target_label}")

    finite = np.isfinite(x)
    if np.any(finite):
        lo, hi = np.percentile(x[finite], [0.5, 99.5])
        span = hi - lo
        if span > 0:
            ax.set_xlim(lo - 0.05 * span, hi + 0.05 * span)


def make_dependence(bundle, target_name: str, output_dir: Path):
    set_style()
    X = bundle["X_test"]
    sv = bundle["shap_values"]
    names = bundle["feature_names"]
    target_label = TARGET_ENG[target_name]

    individual_dir = output_dir / "individual_dependence"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        draw_panel(ax, X[:, i], sv[:, i], name, target_label)
        fig.tight_layout()
        stem = f"{i+1:02d}_{safe_stem(name)}"
        fig.savefig(individual_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
        fig.savefig(individual_dir / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(8.0, 7.0))
    labels = "abcdefghi"
    for i, ax in enumerate(axes.ravel()):
        draw_panel(ax, X[:, i], sv[:, i], names[i], target_label)
        ax.text(-0.17, 1.04, f"({labels[i]})", transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top")
    fig.tight_layout(h_pad=1.5, w_pad=1.3)

    stem = "Fig11_Cohesion_SHAP_Dependence" if target_name == "粘聚力" else "Fig12_Friction_Angle_SHAP_Dependence"
    fig.savefig(output_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "results" / "shap"))
    parser.add_argument("--background", type=int, default=50)
    parser.add_argument("--nsamples", default="auto")
    args = parser.parse_args()

    nsamples = args.nsamples if args.nsamples == "auto" else int(args.nsamples)
    root = Path(args.output)

    for target in ["粘聚力", "内摩擦角"]:
        target_dir = root / ("cohesion" if target == "粘聚力" else "friction_angle")
        bundle = compute_shap_bundle(args.data, target, args.background, nsamples)
        make_dependence(bundle, target, target_dir)
        print(f"Saved dependence plots for {TARGET_ENG[target]} -> {target_dir}")


if __name__ == "__main__":
    main()
