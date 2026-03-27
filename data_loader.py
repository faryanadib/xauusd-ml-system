"""
Data Loader Module
==================
Load, validate, and prepare 1-minute OHLCV CSV data for XAUUSD.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import config

logger = logging.getLogger(__name__)


def load_csv(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load 1-minute OHLCV CSV and return a clean DataFrame with DatetimeIndex (UTC).

    Parameters
    ----------
    path : Path, optional
        Path to CSV file. Defaults to config.DATA_FILE.

    Returns
    -------
    pd.DataFrame
        Columns: open, high, low, close, tick_volume.  Index: DatetimeIndex (UTC).

    Raises
    ------
    FileNotFoundError, ValueError on critical issues.
    """
    path = Path(path) if path else config.DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info("Loading data from %s ...", path)

    # Read CSV – try common timestamp column names
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Rename common aliases
    rename_map = {
        "date": "timestamp",
        "datetime": "timestamp",
        "time": "timestamp",
        "volume": "tick_volume",
        "vol": "tick_volume",
        "tickvol": "tick_volume",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # Ensure required columns
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    # Add tick_volume if missing
    if "tick_volume" not in df.columns:
        logger.warning("tick_volume column missing – filling with zeros.")
        df["tick_volume"] = 0

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.sort_values("timestamp", inplace=True)
    df.set_index("timestamp", inplace=True)
    df = df[["open", "high", "low", "close", "tick_volume"]]

    # Ensure numeric
    for col in ["open", "high", "low", "close", "tick_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["open", "high", "low", "close"], inplace=True)

    logger.info("Loaded %d rows from %s to %s", len(df), df.index.min(), df.index.max())
    return df


# =========================================================================
# VALIDATION
# =========================================================================

def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Run quality checks on the loaded 1m OHLCV data.

    Returns
    -------
    dict with keys: total_rows, date_range, gap_count, outlier_count, warnings.
    """
    report: dict = {
        "total_rows": len(df),
        "date_range": (str(df.index.min()), str(df.index.max())),
        "gap_count": 0,
        "outlier_count": 0,
        "warnings": [],
    }

    checks = [
        "Row count check",
        "Gap detection",
        "Outlier check",
        "Price positivity",
        "OHLC consistency",
    ]
    pbar = tqdm(checks, desc="Data validation", leave=False)

    # 1. Row count
    pbar.set_postfix_str("row count")
    if len(df) < config.MIN_1M_ROWS:
        report["warnings"].append(
            f"Only {len(df)} rows – expected at least {config.MIN_1M_ROWS}."
        )
    next(iter(pbar))  # advance

    # 2. Gaps – expect 1-minute spacing (allow weekends, holidays)
    pbar.set_postfix_str("gap detection")
    diffs = df.index.to_series().diff().dropna()
    gaps = diffs[(diffs > pd.Timedelta(minutes=5)) & (diffs < pd.Timedelta(days=3))]
    report["gap_count"] = len(gaps)
    if len(gaps) > 100:
        report["warnings"].append(
            f"Found {len(gaps)} intra-week gaps > 5 min (sample: {gaps.head(3).values})."
        )

    # 3. Outlier check (|return| > 5%)
    pbar.set_postfix_str("outlier check")
    returns = df["close"].pct_change().dropna()
    outliers = returns[returns.abs() > 0.05]
    report["outlier_count"] = len(outliers)
    if len(outliers) > 0:
        report["warnings"].append(
            f"{len(outliers)} 1m bars with >5% return – inspect for bad ticks."
        )

    # 4. Negative or zero prices
    pbar.set_postfix_str("price positivity")
    bad_prices = (df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
    if bad_prices > 0:
        report["warnings"].append(f"{bad_prices} rows with non-positive prices.")

    # 5. OHLC consistency (high >= low, high >= open/close, low <= open/close)
    pbar.set_postfix_str("OHLC consistency")
    inconsistent = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    ).sum()
    if inconsistent > 0:
        report["warnings"].append(
            f"{inconsistent} rows with inconsistent OHLC values."
        )

    pbar.close()

    for w in report["warnings"]:
        logger.warning(w)

    if not report["warnings"]:
        logger.info("Data quality check passed – no issues found.")

    return report


def prepare_data(
    path: Optional[Path] = None,
    validate: bool = True,
) -> pd.DataFrame:
    """
    High-level function: load CSV → validate → return clean DataFrame.

    Parameters
    ----------
    path : Path, optional
    validate : bool
        Run quality checks (default True).

    Returns
    -------
    pd.DataFrame  (1m OHLCV, DatetimeIndex UTC)
    """
    df = load_csv(path)
    if validate:
        report = check_data_quality(df)
        if report["warnings"]:
            logger.warning(
                "Data has %d warning(s). Review before training.", len(report["warnings"])
            )
    return df


# =========================================================================
# Convenience: split into train / calibration / test chronologically
# =========================================================================

def chronological_split(
    df: pd.DataFrame,
    test_frac: float = 0.10,
    cal_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by time: train | calibration | test (most recent).

    Parameters
    ----------
    df : pd.DataFrame  (already indexed by time)
    test_frac : float   fraction for final test
    cal_frac : float    fraction for calibration (from end of train portion)

    Returns
    -------
    (df_train, df_cal, df_test)
    """
    n = len(df)
    test_start = int(n * (1 - test_frac))
    cal_start = int(test_start * (1 - cal_frac))

    df_train = df.iloc[:cal_start]
    df_cal = df.iloc[cal_start:test_start]
    df_test = df.iloc[test_start:]

    logger.info(
        "Split: train=%d, cal=%d, test=%d (total=%d)",
        len(df_train), len(df_cal), len(df_test), n,
    )
    return df_train, df_cal, df_test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df = prepare_data()
    print(df.head())
    print(df.tail())
    print(f"Shape: {df.shape}")
