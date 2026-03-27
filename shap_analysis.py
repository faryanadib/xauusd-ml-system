"""SHAP Feature Importance Analysis
=====================================
SHAP-based feature selection: keep top features covering 95% cumulative importance.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from tqdm import tqdm

import config

logger = logging.getLogger(__name__)


def compute_shap_importance(
    model: lgb.LGBMClassifier,
    X: pd.DataFrame,
    max_samples: int = 5000,
) -> pd.DataFrame:
    """
    Compute SHAP feature importance using TreeExplainer.

    Parameters
    ----------
    model : fitted LGBMClassifier
    X : feature matrix
    max_samples : subsample for speed

    Returns
    -------
    pd.DataFrame with columns [feature, mean_abs_shap, cumulative_importance]
        sorted by importance descending.
    """
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed. Using LightGBM feature_importances_ instead.")
        return _fallback_importance(model, X)

    # Subsample for speed
    if len(X) > max_samples:
        X_sample = X.sample(max_samples, random_state=42)
    else:
        X_sample = X

    logger.info("Computing SHAP values for %d samples × %d features...", *X_sample.shape)

    explainer = shap.TreeExplainer(model)

    # Process in chunks with progress bar for large datasets
    chunk_size = 500
    n_chunks = (len(X_sample) + chunk_size - 1) // chunk_size
    if n_chunks > 1:
        shap_chunks = []
        for i in tqdm(range(n_chunks), desc="SHAP values", leave=False):
            start = i * chunk_size
            end = min(start + chunk_size, len(X_sample))
            chunk_vals = explainer.shap_values(X_sample.iloc[start:end])
            if isinstance(chunk_vals, list):
                chunk_vals = chunk_vals[1]
            shap_chunks.append(chunk_vals)
        shap_values = np.concatenate(shap_chunks, axis=0)
    else:
        shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values may be a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use class 1 (bullish)

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": mean_abs,
    })
    importance_df.sort_values("mean_abs_shap", ascending=False, inplace=True)
    importance_df.reset_index(drop=True, inplace=True)

    # Cumulative importance
    total = importance_df["mean_abs_shap"].sum()
    importance_df["importance_fraction"] = importance_df["mean_abs_shap"] / total
    importance_df["cumulative_importance"] = importance_df["importance_fraction"].cumsum()

    logger.info("Top 10 features:\n%s", importance_df.head(10).to_string())
    return importance_df


def _fallback_importance(model: lgb.LGBMClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Fallback using built-in LightGBM feature importance."""
    imp = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": imp.astype(float),
    })
    importance_df.sort_values("mean_abs_shap", ascending=False, inplace=True)
    importance_df.reset_index(drop=True, inplace=True)

    total = importance_df["mean_abs_shap"].sum()
    if total > 0:
        importance_df["importance_fraction"] = importance_df["mean_abs_shap"] / total
    else:
        importance_df["importance_fraction"] = 0.0
    importance_df["cumulative_importance"] = importance_df["importance_fraction"].cumsum()

    return importance_df


def select_features(
    importance_df: pd.DataFrame,
    cumulative_threshold: float = config.SHAP_CUMULATIVE_IMPORTANCE,
) -> List[str]:
    """
    Select top features covering `cumulative_threshold` of total importance.

    Parameters
    ----------
    importance_df : output of compute_shap_importance()
    cumulative_threshold : float (default 0.95 = 95%)

    Returns
    -------
    List[str]  selected feature names.
    """
    mask = importance_df["cumulative_importance"] <= cumulative_threshold
    # Include one extra feature to cross the threshold
    n_selected = mask.sum() + 1
    selected = importance_df["feature"].iloc[:n_selected].tolist()

    logger.info(
        "Selected %d / %d features (%.0f%% cumulative importance).",
        len(selected), len(importance_df), cumulative_threshold * 100,
    )
    return selected


def run_shap_selection(
    model: lgb.LGBMClassifier,
    X: pd.DataFrame,
    save: bool = True,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Full SHAP pipeline: compute importance → select features → save.

    Returns
    -------
    (selected_features, importance_df)
    """
    importance_df = compute_shap_importance(model, X)
    selected = select_features(importance_df)

    if save:
        # Save selected features list
        with open(config.FEATURE_LIST_FILE, "w") as f:
            json.dump(selected, f, indent=2)
        logger.info("Saved %d selected features to %s", len(selected), config.FEATURE_LIST_FILE)

        # Save full importance table
        imp_path = config.MODELS_DIR / "shap_importance.csv"
        importance_df.to_csv(imp_path, index=False)
        logger.info("Saved importance table to %s", imp_path)

    return selected, importance_df


def check_feature_dominance(
    model: lgb.LGBMClassifier,
    X_val: pd.DataFrame,
    feature_names: List[str],
    max_samples: int = 3000,
) -> float:
    """
    Compute SHAP values on validation set and check feature dominance.

    Calculates mean absolute SHAP contribution per feature as % of total.
    Logs top 10 features by SHAP contribution.
    Returns dominance_score (% of total SHAP explained by top 1 feature).
    Prints warning if dominance_score > 25%.

    Parameters
    ----------
    model : fitted LGBMClassifier
    X_val : validation feature matrix
    feature_names : list of feature names
    max_samples : subsample for speed

    Returns
    -------
    float  dominance_score (0-100, percentage of total SHAP from top feature)
    """
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed. Using LightGBM feature_importances_ for dominance check.")
        imp = model.feature_importances_
        total = imp.sum()
        if total == 0:
            return 0.0
        top_pct = (imp.max() / total) * 100
        logger.info("Feature dominance (split-based): top feature = %.1f%% of total", top_pct)
        if top_pct > 25:
            logger.warning("⚠ HIGH FEATURE DOMINANCE: top feature explains %.1f%% of importance (>25%%)", top_pct)
        return top_pct

    if len(X_val) > max_samples:
        X_sample = X_val.sample(max_samples, random_state=42)
    else:
        X_sample = X_val

    logger.info("Computing SHAP dominance check for %d samples × %d features...", *X_sample.shape)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For multiclass, shap_values is a list of arrays per class
    if isinstance(shap_values, list):
        # Average absolute SHAP across all classes
        abs_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        abs_shap = np.abs(shap_values)

    mean_abs = abs_shap.mean(axis=0)
    total = mean_abs.sum()
    if total == 0:
        return 0.0

    pct = (mean_abs / total) * 100
    sorted_idx = np.argsort(pct)[::-1]

    logger.info("Top 10 features by SHAP contribution:")
    for rank, idx in enumerate(sorted_idx[:10]):
        fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        logger.info("  %2d. %s: %.2f%%", rank + 1, fname, pct[idx])

    dominance_score = float(pct[sorted_idx[0]])
    if dominance_score > 25:
        logger.warning(
            "⚠ HIGH FEATURE DOMINANCE: top feature '%s' explains %.1f%% of SHAP (>25%%)",
            feature_names[sorted_idx[0]] if sorted_idx[0] < len(feature_names) else f"feature_{sorted_idx[0]}",
            dominance_score,
        )

    return dominance_score


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Run SHAP analysis after initial CPCV training.")
    print("Usage: from shap_analysis import run_shap_selection")
