"""
Feature Builder Module
======================
Loop over 15-minute candle opens, call extract_features(), apply post-processing.

Supports incremental year-by-year processing with checkpoints so that
interrupted builds can be resumed without reprocessing completed years.

NOTE ON PARALLELIZATION:
    Feature extraction is kept **sequential within each year** to maintain
    correct time-series order.  The function ``extract_features`` depends on
    the full historical context up to each candle, so parallelising across
    candle times would violate the look-ahead-free contract.  Instead, we
    gain resilience through *checkpointing*: each completed year is persisted
    to disk and skipped on restart.
"""

import argparse
import hashlib
import logging
import pickle
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from features import extract_features

logger = logging.getLogger(__name__)


# =========================================================================
# Post-processing helpers
# =========================================================================

def _cyclical_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Replace raw time columns with sin/cos pairs."""
    for col, period in config.CYCLICAL_FEATURES.items():
        if col in df.columns:
            vals = df[col].values.astype(float)
            df[f"sin_{col}"] = np.sin(2 * np.pi * vals / period)
            df[f"cos_{col}"] = np.cos(2 * np.pi * vals / period)
            df.drop(columns=[col], inplace=True)
    return df


def _drop_raw_price_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw price-level columns (keep normalised *_dist versions)."""
    to_drop = [c for c in config.RAW_PRICE_COLUMNS if c in df.columns]
    if to_drop:
        logger.info("Dropping %d raw price columns: %s", len(to_drop), to_drop)
        df.drop(columns=to_drop, inplace=True)
    return df


def _impute_nans(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rule-based NaN imputation (NO forward-fill to avoid leakage).
    - RSI columns → 50.0
    - RPR columns → 0.5
    - Everything else → 0.0
    """
    for col in df.columns:
        if df[col].isna().any():
            col_upper = col.upper()
            if "RSI" in col_upper:
                df[col].fillna(config.NAN_IMPUTATION_RULES["RSI"], inplace=True)
            elif "RPR" in col_upper:
                df[col].fillna(config.NAN_IMPUTATION_RULES["RPR"], inplace=True)
            else:
                df[col].fillna(config.NAN_IMPUTATION_RULES["_default"], inplace=True)
    return df


def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply full post-processing pipeline to a feature DataFrame."""
    df = _drop_raw_price_columns(df)
    df = _cyclical_encode(df)
    df = _impute_nans(df)

    # Drop any remaining non-numeric columns
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        logger.info("Dropping non-numeric columns: %s", non_numeric)
        df.drop(columns=non_numeric, inplace=True)

    # Replace infinities
    df.replace([np.inf, -np.inf], 0.0, inplace=True)
    return df


# =========================================================================
# Checkpoint helpers
# =========================================================================

def _checkpoint_path(year: int) -> Path:
    """Return the path for a yearly checkpoint file."""
    return config.CHECKPOINT_DIR / f"features_{year}.pkl"


def _save_checkpoint(df: pd.DataFrame, year: int) -> None:
    """Persist a year's feature DataFrame to a pickle checkpoint."""
    path = _checkpoint_path(year)
    with open(path, "wb") as f:
        pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Checkpoint saved: %s  (%d rows)", path, len(df))


def _load_checkpoint(year: int) -> Optional[pd.DataFrame]:
    """Load a checkpoint. Returns None if it doesn't exist or is corrupt."""
    path = _checkpoint_path(year)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            df = pickle.load(f)
        if not isinstance(df, pd.DataFrame) or df.empty:
            logger.warning("Checkpoint %s is empty or invalid – will rebuild.", path)
            return None
        logger.info("Loaded checkpoint: %s  (%d rows)", path, len(df))
        return df
    except Exception as exc:
        logger.error("Corrupt checkpoint %s: %s – will rebuild.", path, exc)
        return None


def validate_checkpoints(years: List[int]) -> dict:
    """
    Validate all checkpoint files and return a report.

    Returns
    -------
    dict  {year: {"exists": bool, "valid": bool, "rows": int}}
    """
    report = {}
    for year in years:
        path = _checkpoint_path(year)
        entry = {"exists": path.exists(), "valid": False, "rows": 0}
        if entry["exists"]:
            try:
                with open(path, "rb") as f:
                    df = pickle.load(f)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    entry["valid"] = True
                    entry["rows"] = len(df)
            except Exception as exc:
                logger.warning("Checkpoint %s is corrupt: %s", path, exc)
        report[year] = entry
    return report


# =========================================================================
# Year-by-year extraction
# =========================================================================

def _extract_year(
    df_1m: pd.DataFrame,
    year: int,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Extract features for all 15-min candle opens in a single calendar year.

    Parameters
    ----------
    df_1m : full 1-minute OHLCV (needed for look-back context).
    year  : calendar year to process.

    Returns
    -------
    pd.DataFrame  raw (pre-post-processed) feature rows for that year.
    """
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")

    # Generate 15-min candle opens within [start, end)
    range_start = max(df_1m.index.min().ceil("15min"), start)
    range_end = min(df_1m.index.max().floor("15min"), end)
    if range_start >= range_end:
        logger.info("No data for year %d – skipping.", year)
        return pd.DataFrame()

    candle_times = pd.date_range(range_start, range_end, freq="15min")
    candle_times = candle_times[candle_times.dayofweek < 5]  # Mon-Fri

    if len(candle_times) == 0:
        return pd.DataFrame()

    records: list = []
    errors: int = 0
    iterator = tqdm(
        candle_times,
        desc=f"  Year {year}",
        disable=not show_progress,
        leave=False,
    )

    for ct in iterator:
        try:
            feat = extract_features(df_1m, ct)
            if "error" in feat:
                errors += 1
                continue
            feat["candle_time"] = ct
            records.append(feat)
        except Exception as e:
            errors += 1
            if errors <= 5:
                logger.warning("Feature extraction failed at %s: %s", ct, e)

    if errors > 0:
        logger.warning(
            "Year %d: extraction failed for %d / %d candles.",
            year, errors, len(candle_times),
        )

    if not records:
        return pd.DataFrame()

    df_feat = pd.DataFrame(records)
    df_feat.set_index("candle_time", inplace=True)
    df_feat.index = pd.to_datetime(df_feat.index, utc=True)
    return df_feat


# =========================================================================
# Main feature building (with checkpoints)
# =========================================================================

def build_features(
    df_1m: pd.DataFrame,
    candle_times: Optional[pd.DatetimeIndex] = None,
    show_progress: bool = True,
    resume: bool = True,
    rebuild: bool = False,
) -> pd.DataFrame:
    """
    Build feature matrix for all 15-minute candle opens.

    When ``config.ENABLE_CHECKPOINTS`` is True (default), features are built
    year-by-year and saved as pickle checkpoints.  On subsequent runs with
    ``resume=True``, already-completed years are loaded from disk.

    Parameters
    ----------
    df_1m : pd.DataFrame
        1-minute OHLCV data with DatetimeIndex (UTC).
    candle_times : DatetimeIndex, optional
        Specific 15m candle open times.  If provided, the legacy (non-
        checkpoint) code path is used for backward compatibility.
    show_progress : bool
        Show tqdm progress bars.
    resume : bool
        If True (default), load existing checkpoints and skip completed years.
    rebuild : bool
        If True, delete all checkpoints and rebuild from scratch.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by candle open time (15m).
    """
    # ------------------------------------------------------------------
    # Legacy path: explicit candle_times → process all at once (no checkpoints)
    # ------------------------------------------------------------------
    if candle_times is not None:
        return _build_features_legacy(df_1m, candle_times, show_progress)

    # ------------------------------------------------------------------
    # Year-by-year incremental path with checkpoints
    # ------------------------------------------------------------------
    if rebuild:
        logger.info("Rebuild requested – clearing all checkpoints.")
        for p in config.CHECKPOINT_DIR.glob("features_*.pkl"):
            p.unlink()

    # Determine years present in the data
    min_year = df_1m.index.min().year
    max_year = df_1m.index.max().year
    years = list(range(min_year, max_year + 1))

    logger.info(
        "Processing %d year(s): %s", len(years), years,
    )

    yearly_frames: List[pd.DataFrame] = []
    year_bar = tqdm(years, desc="Overall progress", disable=not show_progress)

    for idx, year in enumerate(year_bar):
        year_bar.set_postfix_str(f"year={year}")
        logger.info(
            "Processing year %d... [%d/%d]", year, idx + 1, len(years),
        )

        # Try loading checkpoint
        if resume and config.ENABLE_CHECKPOINTS and not rebuild:
            cached = _load_checkpoint(year)
            if cached is not None:
                yearly_frames.append(cached)
                logger.info("Year %d loaded from checkpoint (%d rows).", year, len(cached))
                continue

        # Extract features for this year
        df_year = _extract_year(df_1m, year, show_progress=show_progress)
        if df_year.empty:
            logger.info("Year %d produced 0 feature rows.", year)
            continue

        # Save checkpoint (raw features before post-processing so we can
        # re-apply post-processing uniformly at the end)
        if config.ENABLE_CHECKPOINTS:
            _save_checkpoint(df_year, year)

        yearly_frames.append(df_year)

    if not yearly_frames:
        raise ValueError("No features extracted – check your data and date range.")

    # Combine all years
    df_feat = pd.concat(yearly_frames, axis=0)
    df_feat.sort_index(inplace=True)

    logger.info("Raw features (combined): %d rows × %d columns", *df_feat.shape)

    # Post-processing pipeline
    df_feat = _postprocess(df_feat)

    logger.info("Final features: %d rows × %d columns", *df_feat.shape)

    # Save combined output as CSV (as requested) and parquet
    csv_path = config.DATA_DIR / "features.csv"
    df_feat.to_csv(csv_path)
    logger.info("Saved combined features to %s", csv_path)

    return df_feat


def _build_features_legacy(
    df_1m: pd.DataFrame,
    candle_times: pd.DatetimeIndex,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Original single-pass feature building (backward-compatible)."""
    candle_times = candle_times[candle_times.dayofweek < 5]

    records: list = []
    errors: int = 0
    iterator = tqdm(candle_times, desc="Extracting features", disable=not show_progress)

    for ct in iterator:
        try:
            feat = extract_features(df_1m, ct)
            if "error" in feat:
                errors += 1
                continue
            feat["candle_time"] = ct
            records.append(feat)
        except Exception as e:
            errors += 1
            if errors <= 5:
                logger.warning("Feature extraction failed at %s: %s", ct, e)

    if errors > 0:
        logger.warning("Feature extraction failed for %d / %d candles.", errors, len(candle_times))

    if not records:
        raise ValueError("No features extracted – check your data and date range.")

    df_feat = pd.DataFrame(records)
    df_feat.set_index("candle_time", inplace=True)
    df_feat.index = pd.to_datetime(df_feat.index, utc=True)

    logger.info("Raw features: %d rows × %d columns", *df_feat.shape)

    df_feat = _postprocess(df_feat)

    logger.info("Final features: %d rows × %d columns", *df_feat.shape)
    return df_feat


# =========================================================================
# Single-candle extraction (production / real-time)
# =========================================================================

def build_features_single(
    df_1m: pd.DataFrame,
    current_time: pd.Timestamp,
) -> pd.Series:
    """
    Extract features for a single 15m candle open (production use).

    Parameters
    ----------
    df_1m : pd.DataFrame
        Recent 1-minute OHLCV data (at least 500 bars).
    current_time : pd.Timestamp
        Open time of the candle to predict.

    Returns
    -------
    pd.Series  of feature values.
    """
    feat = extract_features(df_1m, current_time)
    if "error" in feat:
        raise ValueError(f"Feature extraction error: {feat['error']}")

    sr = pd.Series(feat)

    # Post-processing (same as batch)
    df_tmp = sr.to_frame().T

    df_tmp = _drop_raw_price_columns(df_tmp)
    df_tmp = _cyclical_encode(df_tmp)

    # Impute
    for col in df_tmp.columns:
        if pd.isna(df_tmp[col].iloc[0]):
            col_upper = col.upper()
            if "RSI" in col_upper:
                df_tmp[col] = config.NAN_IMPUTATION_RULES["RSI"]
            elif "RPR" in col_upper:
                df_tmp[col] = config.NAN_IMPUTATION_RULES["RPR"]
            else:
                df_tmp[col] = config.NAN_IMPUTATION_RULES["_default"]

    # Drop non-numeric
    non_numeric = df_tmp.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        df_tmp.drop(columns=non_numeric, inplace=True)

    df_tmp.replace([np.inf, -np.inf], 0.0, inplace=True)

    return df_tmp.iloc[0]


# =========================================================================
# CLI
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build feature matrix with optional checkpointing.",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Resume from existing checkpoints (default: True).",
    )
    parser.add_argument(
        "--rebuild", action="store_true", default=False,
        help="Force rebuild – delete all checkpoints first.",
    )
    parser.add_argument(
        "--validate-checkpoints", action="store_true", default=False,
        help="Validate existing checkpoints and exit.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if args.validate_checkpoints:
        # Quick validation mode
        import glob as _glob
        years_found = sorted(
            int(p.stem.split("_")[1])
            for p in config.CHECKPOINT_DIR.glob("features_*.pkl")
        )
        if not years_found:
            print("No checkpoints found.")
            sys.exit(0)
        report = validate_checkpoints(years_found)
        for yr, info in report.items():
            status = "✓ valid" if info["valid"] else "✗ INVALID"
            print(f"  {yr}: {status}  ({info['rows']} rows)")
        sys.exit(0)

    from data_loader import prepare_data

    df_1m = prepare_data()
    df_feat = build_features(
        df_1m,
        resume=args.resume,
        rebuild=args.rebuild,
    )
    print(df_feat.head())
    print(f"Feature matrix shape: {df_feat.shape}")
    df_feat.to_parquet(config.DATA_DIR / "features.parquet")
    logger.info("Saved to %s", config.DATA_DIR / "features.parquet")
