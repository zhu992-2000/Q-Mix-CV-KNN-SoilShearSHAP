# -*- coding: utf-8 -*-
"""Figures 9-10: global SHAP importance and summary plots for selected KNN models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap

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
        "svg.fonttype": "none",
    })


def make_global_figure(bundle, target_name: str, output_dir: Path):
    set_style()
    X_df = pd.DataFrame(bundle["X_test"], columns=bundle["feature_names"])
    sv = bundle["shap_values"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.7))

    plt.sca(ax1)
    shap.summary_plot(sv, X_df, plot_type="bar", show=False, plot_size=None)
    ax1.set_xlabel("Mean |SHAP value|")
    ax1.text(-0.18, 1.02, "(a)", transform=ax1.transAxes, fontsize=10, fontweight="bold")

    plt.sca(ax2)
    shap.summary_plot(sv, X_df, show=False, plot_size=None)
    ax2.set_xlabel("SHAP value")
    ax2.text(-0.18, 1.02, "(b)", transform=ax2.transAxes, fontsize=10, fontweight="bold")

    fig.suptitle(TARGET_ENG[target_name], fontsize=9, y=1.01)
    fig.tight_layout(w_pad=2.0)

    stem = "Fig09_Cohesion_SHAP" if target_name == "粘聚力" else "Fig10_Friction_Angle_SHAP"
    fig.savefig(output_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "results" / "shap"))
    parser.add_argument("--background", type=int, default=50)
    parser.add_argument("--nsamples", default="auto", help="Kernel SHAP nsamples; use 'auto' or an integer.")
    args = parser.parse_args()

    nsamples = args.nsamples if args.nsamples == "auto" else int(args.nsamples)
    root = Path(args.output)

    for target in ["粘聚力", "内摩擦角"]:
        target_dir = root / ("cohesion" if target == "粘聚力" else "friction_angle")
        bundle = compute_shap_bundle(args.data, target, args.background, nsamples)
        make_global_figure(bundle, target, target_dir)
        print(
            f"{TARGET_ENG[target]}: inner-CV R2={bundle['best_cv_r2']:.4f}; "
            f"independent-test R2={bundle['test_r2']:.4f}"
        )


if __name__ == "__main__":
    main()
