"""
Configuration Module for XAUUSD ML Prediction System
=====================================================
All hyperparameters, paths, and thresholds in one place.
"""

import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Default data file
DATA_FILE = DATA_DIR / "XAUUSD_1m.csv"

# Model artifacts (legacy single-model paths, kept for backward compat)
MODEL_FILE = MODELS_DIR / "lgbm_final.txt"
CALIBRATOR_FILE = MODELS_DIR / "calibrator.pkl"
FEATURE_LIST_FILE = MODELS_DIR / "selected_features.json"
SCALER_FILE = MODELS_DIR / "scaler.pkl"  # not used for LightGBM but reserved

# Logs
PREDICTION_LOG = LOGS_DIR / "predictions.csv"
MONITOR_LOG = LOGS_DIR / "monitor.csv"
DRIFT_LOG = LOGS_DIR / "drift.csv"

# Checkpoints
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
ENABLE_CHECKPOINTS = True

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, CHECKPOINT_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def model_file_for_tf(timeframe: str) -> Path:
    """Return model file path for a given timeframe."""
    return MODELS_DIR / f"model_{timeframe}.lgb"


def model_phase1_file_for_tf(timeframe: str) -> Path:
    """Return Phase 1 (curriculum) model file path."""
    return MODELS_DIR / f"model_{timeframe}_phase1.lgb"


def features_file_for_tf(timeframe: str) -> Path:
    """Return feature list file path for a given timeframe."""
    return MODELS_DIR / f"features_{timeframe}.json"


def calibrator_file_for_tf(timeframe: str) -> Path:
    """Return calibrator file path for a given timeframe."""
    return MODELS_DIR / f"calibrator_{timeframe}.pkl"


def report_file_for_tf(timeframe: str) -> Path:
    """Return report CSV path for a given timeframe."""
    return REPORTS_DIR / f"final_test_predictions_{timeframe}.csv"


# =============================================================================
# DATA
# =============================================================================
# Expected CSV columns (lowercase)
OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "tick_volume"]

# Minimum rows of 1m data required (roughly 1 year)
MIN_1M_ROWS = 200_000

# Timezone
DATA_TZ = "UTC"


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================
# Cyclical time features to encode (raw column → period)
CYCLICAL_FEATURES = {
    "Hour_of_Day": 24,
    "Minute_of_Day": 1440,
    "Day_of_Week": 7,
}

# Raw price-level columns to DROP after feature extraction
# (keep only *_dist normalized versions)
RAW_PRICE_COLUMNS = [
    "Asia_High", "Asia_Low", "London_High", "London_Low",
    "NY_High", "NY_Low",
    "PDH1", "PDL1", "PDC1", "PDH2", "PDL2", "PDC2",
    "PDH3", "PDL3", "PDC3",
    "ref_price", "close_prev",
]

# NaN imputation rules
# Keys: substring patterns in column name → fill value
NAN_IMPUTATION_RULES = {
    "RSI": 50.0,
    "RPR": 0.5,
    # Default for distance/direction features
    "_default": 0.0,
}


# =============================================================================
# LABELLING (3-CLASS: BULLISH / RANGE / BEARISH)
# =============================================================================
LABEL_COLUMN = "target"

# 3-class labels
NUM_CLASSES = 3
LABEL_BULLISH = 2
LABEL_RANGE = 1
LABEL_BEARISH = 0

# RANGE threshold: absolute return below this percentile → RANGE
# Computed from 25th percentile of absolute returns in data.
# This is a default placeholder; actual value is computed at labeling time.
RANGE_THRESHOLD_PCT = 0.02  # 0.02% default; overridden by data analysis

# Optional: minimum ATR move filter (fraction of ATR_15m).
# Set to 0.0 to disable.
ATR_FILTER_FRACTION = 0.0


# =============================================================================
# MULTI-TIMEFRAME
# =============================================================================
TIMEFRAMES = ["1m", "15m", "1h", "4h", "1D"]

# Forward-bar counts for labeling (in 1m bars)
TIMEFRAME_HORIZONS = {
    "1m": 1,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1D": 1440,
}

# Default timeframe for backward compatibility
DEFAULT_TIMEFRAME = "15m"


# =============================================================================
# CURRICULUM LEARNING
# =============================================================================
CURRICULUM_PHASE1_ONLY_STRONG = True   # enable/disable phase 1 filtering
MOVE_TIER_STRONG_PERCENTILE = 60       # top X% = strong (abs move above 60th pctl)
MOVE_TIER_MEDIUM_PERCENTILE = 25       # bottom Y% = weak/range (abs move below 25th pctl)
CURRICULUM_STRONG_WEIGHT = 1.0
CURRICULUM_MEDIUM_WEIGHT = 0.5
CURRICULUM_WEAK_WEIGHT = 0.2


# =============================================================================
# SAMPLE WEIGHTS (EWMA)
# =============================================================================
EWMA_HALFLIFE_DAYS = 365  # in calendar days (increased from 180 to give more weight to 2020-2022 data)
# Converted to 15m bars: ~180 * 24 * 4 = 17280 (forex ~5.5 trading days/week)
# But we use actual timestamps for exact calculation


# =============================================================================
# CPCV (Combinatorial Purged K-Fold Cross-Validation)
# =============================================================================
CPCV_N_SPLITS = 6   # N groups
CPCV_K_TEST = 2     # k groups in test
CPCV_PURGE_BARS = 28  # purge gap (15m bars)
CPCV_EMBARGO_BARS = 6  # embargo after test block (15m bars)


# =============================================================================
# LightGBM
# =============================================================================
LGBM_BASELINE_PARAMS = {
    "objective": "multiclass",
    "metric": "multi_logloss",
    "num_class": NUM_CLASSES,
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "max_depth": 6,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "feature_fraction": 0.6,
    "feature_fraction_bynode": 0.6,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "max_bin": 128,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
}

# Feature dominance thresholds (CHANGE 4)
FEATURE_DOMINANCE_WARN_PCT = 15    # warn if single feature > 15% importance
FEATURE_DOMINANCE_MAX_PCT = 20     # hard cap: retrain if > 20%
FEATURE_DOMINANCE_MAX_RETRIES = 3  # max retraining attempts
FEATURE_FRACTION_REDUCTION = 0.05  # reduce feature_fraction by this per retry
FEATURE_FRACTION_MIN = 0.4         # minimum feature_fraction

# Optuna search space
OPTUNA_SEARCH_SPACE = {
    "num_leaves": (20, 150),          # expanded from (15, 63)
    "learning_rate": (0.005, 0.05),   # expanded from (0.01, 0.1), sampled log-scale
    "n_estimators": (500, 3000),      # expanded from (200, 1500)
    "max_depth": (4, 10),
    "min_child_samples": (20, 150),
    "subsample": (0.6, 0.95),
    "colsample_bytree": (0.5, 0.95),
    "reg_alpha": (1e-3, 10.0),
    "reg_lambda": (1e-3, 10.0),
}

OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = 3600  # seconds


# =============================================================================
# FEATURE SELECTION (SHAP)
# =============================================================================
SHAP_CUMULATIVE_IMPORTANCE = 0.95  # Keep features covering 95% cumulative SHAP


# =============================================================================
# CALIBRATION
# =============================================================================
CALIBRATION_HOLDOUT_FRAC = 0.15  # last 15% of training data for calibration


# =============================================================================
# EVALUATION / PRODUCTION THRESHOLDS
# =============================================================================
CONFIDENCE_THRESHOLD = 0.75  # P > 75% to generate signal
ACCURACY_TARGET_LOW = 0.70
ACCURACY_TARGET_HIGH = 0.78

# Volatility regime filter
VR_15M_LOW = 0.5
VR_15M_HIGH = 2.0

# Retrain trigger: accuracy below this over 200+ signals
RETRAIN_ACCURACY_THRESHOLD = 0.52
RETRAIN_MIN_SIGNALS = 200


# =============================================================================
# SERVER
# =============================================================================
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000

# Maximum 1m bars accepted in a single request
MAX_REQUEST_BARS = 10_000
# Minimum 1m bars required for feature extraction
MIN_REQUEST_BARS = 500


# =============================================================================
# MONITORING / DRIFT
# =============================================================================
DRIFT_KS_THRESHOLD = 0.1  # KS stat > 0.1 triggers drift alert
DRIFT_CHECK_INTERVAL = 100  # Check every N predictions


# =============================================================================
# PARALLELIZATION
# =============================================================================
N_JOBS = -1  # -1 = all cores, 1 = sequential
