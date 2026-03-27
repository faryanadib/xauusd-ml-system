"""Plotting Module
==================
Reliability diagram, CPCV performance distribution, feature importance chart.
All plots saved to models/ directory.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def _get_matplotlib():
    """Import matplotlib with Agg backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    y_prob_cal: Optional[np.ndarray] = None,
    n_bins: int = 10,
    save_path: Optional[Path] = None,
):
    """
    Plot reliability (calibration) diagram.

    Parameters
    ----------
    y_true : binary labels
    y_prob_raw : raw model probabilities
    y_prob_cal : calibrated probabilities (optional)
    n_bins : number of bins
    save_path : where to save the plot
    """
    plt = _get_matplotlib()
    from sklearn.calibration import calibration_curve

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Raw probabilities
    frac_pos_raw, mean_pred_raw = calibration_curve(y_true, y_prob_raw, n_bins=n_bins)
    ax1.plot(mean_pred_raw, frac_pos_raw, "s-", label="Raw", color="tab:blue")

    if y_prob_cal is not None:
        frac_pos_cal, mean_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=n_bins)
        ax1.plot(mean_pred_cal, frac_pos_cal, "o-", label="Calibrated", color="tab:green")

    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Fraction of Positives")
    ax1.set_title("Reliability Diagram")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Histogram of predictions
    ax2.hist(y_prob_raw, bins=50, alpha=0.5, label="Raw", color="tab:blue")
    if y_prob_cal is not None:
        ax2.hist(y_prob_cal, bins=50, alpha=0.5, label="Calibrated", color="tab:green")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Count")
    ax2.set_title("Prediction Distribution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or config.MODELS_DIR / "reliability_diagram.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Reliability diagram saved to %s", save_path)


def plot_cpcv_distribution(
    cpcv_results: Dict,
    save_path: Optional[Path] = None,
):
    """
    Plot distribution of CPCV metrics across splits.
    """
    plt = _get_matplotlib()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metrics = [
        ("brier_scores", "Brier Score", "tab:red"),
        ("accuracies", "Accuracy", "tab:blue"),
        ("aucs", "AUC", "tab:green"),
    ]

    for ax, (key, label, color) in zip(axes, metrics):
        values = cpcv_results.get(key, [])
        if not values:
            continue

        ax.bar(range(len(values)), values, color=color, alpha=0.7)
        ax.axhline(np.mean(values), color="black", linestyle="--",
                   label=f"Mean: {np.mean(values):.4f}")
        ax.set_xlabel("CPCV Split")
        ax.set_ylabel(label)
        ax.set_title(f"{label} across CPCV Splits")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or config.MODELS_DIR / "cpcv_distribution.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("CPCV distribution plot saved to %s", save_path)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 30,
    save_path: Optional[Path] = None,
):
    """
    Horizontal bar chart of top N features by SHAP importance.
    """
    plt = _get_matplotlib()

    top = importance_df.head(top_n).copy()
    top = top.iloc[::-1]  # reverse for horizontal bar

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    bars = ax.barh(
        top["feature"],
        top["mean_abs_shap"],
        color="tab:orange",
        alpha=0.8,
    )
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Features by SHAP Importance")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    save_path = save_path or config.MODELS_DIR / "feature_importance.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Feature importance plot saved to %s", save_path)


def plot_accuracy_vs_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[Path] = None,
):
    """
    Plot accuracy and signal count at various confidence thresholds.
    """
    plt = _get_matplotlib()
    from evaluate import accuracy_at_threshold

    thresholds = np.arange(0.50, 0.96, 0.01)
    accs = []
    counts = []

    for t in thresholds:
        res = accuracy_at_threshold(y_true, y_prob, t)
        accs.append(res["accuracy"])
        counts.append(res["n_signals"])

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    ax1.plot(thresholds * 100, accs, "b-", linewidth=2, label="Accuracy")
    ax2.bar(thresholds * 100, counts, alpha=0.3, color="gray", label="Signal Count")

    ax1.set_xlabel("Confidence Threshold (%)")
    ax1.set_ylabel("Accuracy", color="blue")
    ax2.set_ylabel("Signal Count", color="gray")
    ax1.set_title("Accuracy vs Confidence Threshold")

    ax1.axhline(0.70, color="green", linestyle="--", alpha=0.5, label="Target 70%")
    ax1.axvline(75, color="red", linestyle="--", alpha=0.5, label="Default 75%")

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or config.MODELS_DIR / "accuracy_vs_threshold.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Accuracy vs threshold plot saved to %s", save_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Plot functions ready. Import and call after training.")
