"""
Label Construction Module
=========================
Build 3-class target labels (BULLISH=2, RANGE=1, BEARISH=0) for candle direction.
Supports multi-timeframe labeling by resampling from 1m data.
Strict no-look-ahead: only use info available at the open of the predicted candle.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# Label names for display
LABEL_NAMES = {config.LABEL_BULLISH: "BULLISH", config.LABEL_RANGE: "RANGE", config.LABEL_BEARISH: "BEARISH"}


def _resample_freq(timeframe: str) -> str:
    """Convert timeframe string to pandas resample frequency."""
    mapping = {"1m": "1min", "15m": "15min", "1h": "1h", "4h": "4h", "1D": "1D"}
    return mapping.get(timeframe, "15min")


def _compute_range_threshold(returns: np.ndarray) -> float:
    """
    Compute RANGE threshold as the 25th percentile of absolute returns.
    Ensures ~25% of samples are labeled RANGE.
    """
    abs_ret = np.abs(returns[~np.isnan(returns)])
    if len(abs_ret) == 0:
        return 0.0
    threshold = np.percentile(abs_ret, 25)
    return float(threshold)


def build_labels(
    df_1m: pd.DataFrame,
    candle_times: pd.DatetimeIndex,
    atr_filter: float = 0.0,
    timeframe: str = "15m",
) -> pd.Series:
    """
    Build 3-class labels: BULLISH (2), RANGE (1), BEARISH (0) for each candle.

    The RANGE class is assigned when the absolute return is below the 25th
    percentile of all absolute returns in the dataset.

    Parameters
    ----------
    df_1m : pd.DataFrame
        1-minute OHLCV with DatetimeIndex (UTC).
    candle_times : pd.DatetimeIndex
        Open times of candles (aligned to timeframe grid).
    atr_filter : float
        Minimum move as fraction of ATR to keep label. 0.0 = no filter.
    timeframe : str
        Target timeframe (e.g. "15m", "1h", "4h", "1D").

    Returns
    -------
    pd.Series
        Index = candle_time (UTC), values = 0, 1, or 2, NaN for filtered/unavailable.
    """
    horizon = config.TIMEFRAME_HORIZONS.get(timeframe, 15)

    # First pass: compute returns for threshold calculation
    returns = {}
    candle_data = {}
    for ct in candle_times:
        candle_end = ct + pd.Timedelta(minutes=horizon)
        mask = (df_1m.index >= ct) & (df_1m.index < candle_end)
        bars = df_1m.loc[mask]

        if bars.empty or len(bars) < 1:
            returns[ct] = np.nan
            continue

        candle_open = bars["open"].iloc[0]
        candle_close = bars["close"].iloc[-1]

        if candle_open != 0:
            ret = (candle_close - candle_open) / candle_open
        else:
            ret = 0.0

        returns[ct] = ret
        candle_data[ct] = (candle_open, candle_close)

    # Compute RANGE threshold from 25th percentile of absolute returns
    all_returns = np.array(list(returns.values()))
    range_threshold = _compute_range_threshold(all_returns)
    logger.info("RANGE threshold for %s: %.6f (25th pctl of |returns|)", timeframe, range_threshold)

    # Update config (informational)
    config.RANGE_THRESHOLD_PCT = range_threshold

    # Second pass: assign labels
    labels = {}
    for ct in candle_times:
        ret = returns.get(ct, np.nan)
        if np.isnan(ret):
            labels[ct] = np.nan
            continue

        abs_ret = abs(ret)
        if abs_ret < range_threshold:
            labels[ct] = config.LABEL_RANGE
        elif ret > 0:
            labels[ct] = config.LABEL_BULLISH
        else:
            labels[ct] = config.LABEL_BEARISH

    sr = pd.Series(labels, name=config.LABEL_COLUMN)
    sr.index = pd.to_datetime(sr.index, utc=True)
    sr.index.name = "candle_time"

    # Optional ATR filter
    if atr_filter > 0.0:
        sr = _apply_atr_filter(df_1m, sr, atr_filter)

    valid = sr.dropna()
    if len(valid) > 0:
        counts = valid.value_counts().to_dict()
        n = len(valid)
        bullish_pct = counts.get(config.LABEL_BULLISH, 0) / n * 100
        range_pct = counts.get(config.LABEL_RANGE, 0) / n * 100
        bearish_pct = counts.get(config.LABEL_BEARISH, 0) / n * 100
    else:
        bullish_pct = range_pct = bearish_pct = 0.0

    logger.info(
        "Labels built [%s]: %d total, %d valid, %.1f%% bullish, %.1f%% range, %.1f%% bearish",
        timeframe, len(sr), len(valid), bullish_pct, range_pct, bearish_pct,
    )
    return sr


def build_labels_for_timeframe(
    df_1m: pd.DataFrame,
    timeframe: str,
) -> pd.Series:
    """
    Resample 1m data to target timeframe, apply labeling logic, return labels.

    Parameters
    ----------
    df_1m : pd.DataFrame
        1-minute OHLCV with DatetimeIndex (UTC).
    timeframe : str
        One of config.TIMEFRAMES.

    Returns
    -------
    pd.Series with 3-class labels aligned to candle open times.
    """
    freq = _resample_freq(timeframe)
    horizon = config.TIMEFRAME_HORIZONS.get(timeframe, 15)

    # Generate candle open times from the 1m data
    start = df_1m.index.min().ceil(freq)
    end = df_1m.index.max().floor(freq) - pd.Timedelta(minutes=horizon)
    if start >= end:
        return pd.Series(dtype=float, name=config.LABEL_COLUMN)

    candle_times = pd.date_range(start, end, freq=freq)
    # Filter weekdays only (Mon-Fri)
    candle_times = candle_times[candle_times.dayofweek < 5]

    return build_labels(df_1m, candle_times, atr_filter=config.ATR_FILTER_FRACTION, timeframe=timeframe)


def compute_move_strength(
    df_1m: pd.DataFrame,
    timeframe: str,
    candle_times: pd.DatetimeIndex,
) -> pd.Series:
    """
    Calculate absolute price move for each candle and classify into tiers.

    Returns
    -------
    pd.Series with values:
        - 'strong' : top 40% of absolute moves (above MOVE_TIER_STRONG_PERCENTILE)
        - 'medium' : middle 35%
        - 'weak'   : bottom 25% (below MOVE_TIER_MEDIUM_PERCENTILE)
    """
    horizon = config.TIMEFRAME_HORIZONS.get(timeframe, 15)
    abs_moves = {}

    for ct in candle_times:
        candle_end = ct + pd.Timedelta(minutes=horizon)
        mask = (df_1m.index >= ct) & (df_1m.index < candle_end)
        bars = df_1m.loc[mask]

        if bars.empty or len(bars) < 1:
            abs_moves[ct] = np.nan
            continue

        candle_open = bars["open"].iloc[0]
        candle_close = bars["close"].iloc[-1]
        if candle_open != 0:
            abs_moves[ct] = abs((candle_close - candle_open) / candle_open)
        else:
            abs_moves[ct] = 0.0

    sr = pd.Series(abs_moves)
    valid = sr.dropna()
    if len(valid) == 0:
        return pd.Series("weak", index=candle_times, name="move_tier")

    strong_threshold = np.percentile(valid, config.MOVE_TIER_STRONG_PERCENTILE)
    weak_threshold = np.percentile(valid, config.MOVE_TIER_MEDIUM_PERCENTILE)

    def classify(val):
        if pd.isna(val):
            return "weak"
        if val >= strong_threshold:
            return "strong"
        elif val <= weak_threshold:
            return "weak"
        else:
            return "medium"

    tiers = sr.map(classify)
    tiers.name = "move_tier"

    # Log distribution
    tier_counts = tiers.value_counts()
    logger.info(
        "Move tiers [%s]: strong=%d, medium=%d, weak=%d (thresholds: strong>=%.6f, weak<=%.6f)",
        timeframe,
        tier_counts.get("strong", 0),
        tier_counts.get("medium", 0),
        tier_counts.get("weak", 0),
        strong_threshold,
        weak_threshold,
    )
    return tiers


def _apply_atr_filter(
    df_1m: pd.DataFrame,
    labels: pd.Series,
    atr_frac: float,
) -> pd.Series:
    """
    Set label to NaN if candle range < atr_frac × ATR_15m.
    This removes low-volatility / noise candles.
    """
    from features import calculate_atr, resample_to_timeframe

    filtered_count = 0
    for ct in labels.index:
        if pd.isna(labels[ct]):
            continue
        df_before = df_1m[df_1m.index < ct]
        if len(df_before) < 300:
            continue
        df_15m = resample_to_timeframe(df_before, "15min", ct)
        if len(df_15m) < 15:
            continue
        atr_val = calculate_atr(df_15m, 14).iloc[-1]

        candle_end = ct + pd.Timedelta(minutes=15)
        mask = (df_1m.index >= ct) & (df_1m.index < candle_end)
        bars = df_1m.loc[mask]
        if bars.empty:
            continue
        candle_range = bars["high"].max() - bars["low"].min()

        if candle_range < atr_frac * atr_val:
            labels[ct] = np.nan
            filtered_count += 1

    if filtered_count:
        logger.info("ATR filter removed %d low-volatility candles.", filtered_count)
    return labels


def align_features_labels(
    df_features: pd.DataFrame,
    labels: pd.Series,
) -> tuple:
    """
    Align feature matrix and labels on their shared index, drop NaN labels.

    Returns
    -------
    (X: pd.DataFrame, y: pd.Series)  both with matching DatetimeIndex.
    """
    common = df_features.index.intersection(labels.dropna().index)
    X = df_features.loc[common]
    y = labels.loc[common]

    # Drop any rows where y is still NaN
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask].astype(int)

    logger.info("Aligned: %d samples, %d features", len(X), X.shape[1])
    return X, y


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from data_loader import prepare_data

    df_1m = prepare_data()
    start = df_1m.index.min().ceil("15min")
    end = df_1m.index.max().floor("15min")
    candle_times = pd.date_range(start, end, freq="15min")
    candle_times = candle_times[candle_times.dayofweek < 5]

    labels = build_labels(df_1m, candle_times, atr_filter=config.ATR_FILTER_FRACTION)
    print(labels.value_counts())
