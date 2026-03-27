"""
Sample Weights Module
=====================
EWMA (Exponentially Weighted Moving Average) sample weights
so the model focuses more on recent market conditions.
"""

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def compute_ewma_weights(
    index: pd.DatetimeIndex,
    half_life_days: int = config.EWMA_HALFLIFE_DAYS,
) -> np.ndarray:
    """
    Compute EWMA sample weights based on timestamp distance from the most
    recent sample.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Timestamps of training samples (must be sorted ascending).
    half_life_days : int
        Half-life in calendar days.  After this many days, weight = 0.5.

    Returns
    -------
    np.ndarray
        Weights array (same length as index), normalised so max = 1.0.
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.to_datetime(index, utc=True)

    # Distance in days from the most recent sample
    latest = index.max()
    days_ago = (latest - index).total_seconds() / 86400.0

    # Exponential decay: w = exp(-ln(2) / half_life * days_ago)
    decay = np.log(2) / half_life_days
    weights = np.exp(-decay * days_ago)

    # Normalise so the most recent sample = 1.0
    weights = weights / weights.max()

    logger.info(
        "EWMA weights: half_life=%d days, min=%.4f, median=%.4f, max=%.4f",
        half_life_days, weights.min(), np.median(weights), weights.max(),
    )
    return weights


def compute_ewma_weights_for_subset(
    full_index: pd.DatetimeIndex,
    subset_mask: np.ndarray,
    half_life_days: int = config.EWMA_HALFLIFE_DAYS,
) -> np.ndarray:
    """
    Compute EWMA weights for a training fold subset, still using the latest
    date of the FULL dataset as the reference point.

    This ensures consistent weighting across CPCV folds.

    Parameters
    ----------
    full_index : pd.DatetimeIndex
        Full dataset timestamps.
    subset_mask : np.ndarray of bool
        Mask selecting the training subset.
    half_life_days : int

    Returns
    -------
    np.ndarray  weights for the subset only.
    """
    all_weights = compute_ewma_weights(full_index, half_life_days)
    return all_weights[subset_mask]


def apply_curriculum_weights(
    base_weights: np.ndarray,
    move_tiers: pd.Series,
) -> np.ndarray:
    """
    Take existing EWMA weights and multiply element-wise by curriculum
    weight multiplier based on each sample's move tier.

    Parameters
    ----------
    base_weights : np.ndarray
        EWMA sample weights.
    move_tiers : pd.Series
        Move tier labels ('strong', 'medium', 'weak') aligned to base_weights.

    Returns
    -------
    np.ndarray  combined weights (EWMA × curriculum multiplier).
    """
    tier_map = {
        "strong": config.CURRICULUM_STRONG_WEIGHT,
        "medium": config.CURRICULUM_MEDIUM_WEIGHT,
        "weak": config.CURRICULUM_WEAK_WEIGHT,
    }
    multipliers = move_tiers.map(tier_map).fillna(config.CURRICULUM_WEAK_WEIGHT).values
    combined = base_weights * multipliers

    logger.info(
        "Curriculum weights applied: strong=%.1f, medium=%.1f, weak=%.1f | "
        "combined min=%.4f, median=%.4f, max=%.4f",
        config.CURRICULUM_STRONG_WEIGHT, config.CURRICULUM_MEDIUM_WEIGHT,
        config.CURRICULUM_WEAK_WEIGHT,
        combined.min(), np.median(combined), combined.max(),
    )
    return combined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    # Quick demo
    dates = pd.date_range("2020-01-01", periods=1000, freq="15min", tz="UTC")
    w = compute_ewma_weights(dates)
    print(f"Weights shape: {w.shape}")
    print(f"First 5: {w[:5]}")
    print(f"Last 5:  {w[-5:]}")
