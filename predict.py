"""Production Prediction Module
================================
Clean prediction function for live inference.
Supports 3-class (BULLISH/RANGE/BEARISH) and multi-timeframe models.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from calibration import load_calibrator
from feature_builder import build_features_single
from labels import LABEL_NAMES

logger = logging.getLogger(__name__)

# Module-level cache for model artifacts, keyed by timeframe
_models: Dict[str, lgb.Booster] = {}
_calibrators: Dict[str, dict] = {}
_feature_lists: Dict[str, list] = {}


def _load_artifacts(timeframe: str = None):
    """Load model, calibrator, and feature list for a given timeframe."""
    if timeframe is None:
        timeframe = config.DEFAULT_TIMEFRAME

    if timeframe not in _models:
        # Try timeframe-specific model first, then fall back to legacy
        model_path = config.model_file_for_tf(timeframe)
        if not model_path.exists():
            # Fall back to legacy model file
            model_path = config.MODEL_FILE
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run training first.")
        _models[timeframe] = lgb.Booster(model_file=str(model_path))
        logger.info("Model loaded from %s for timeframe=%s", model_path, timeframe)

    if timeframe not in _calibrators:
        cal_path = config.calibrator_file_for_tf(timeframe)
        if not cal_path.exists():
            cal_path = config.CALIBRATOR_FILE
        if cal_path.exists():
            _calibrators[timeframe] = load_calibrator(cal_path)
        else:
            logger.warning("No calibrator found for %s – using raw probabilities.", timeframe)
            _calibrators[timeframe] = None

    if timeframe not in _feature_lists:
        feat_path = config.features_file_for_tf(timeframe)
        if not feat_path.exists():
            feat_path = config.FEATURE_LIST_FILE
        if feat_path.exists():
            with open(feat_path) as f:
                _feature_lists[timeframe] = json.load(f)
            logger.info("Feature list loaded for %s: %d features", timeframe, len(_feature_lists[timeframe]))
        else:
            logger.warning("No feature list found for %s – using all features.", timeframe)
            _feature_lists[timeframe] = None


def predict(
    df_1m: pd.DataFrame,
    current_time: pd.Timestamp,
    timeframe: str = None,
) -> Dict:
    """
    Production prediction for a single candle.

    Parameters
    ----------
    df_1m : pd.DataFrame
        Recent 1-minute OHLCV data (at least 500 rows).
    current_time : pd.Timestamp
        Open time of the candle to predict.
    timeframe : str, optional
        Timeframe to predict for (default: config.DEFAULT_TIMEFRAME).

    Returns
    -------
    dict with keys:
        direction     : str  ("BULLISH", "BEARISH", "RANGE", "NO_SIGNAL")
        confidence    : float (0-100 percentage)
        prob_bullish  : float
        prob_range    : float
        prob_bearish  : float
        signal_active : bool
        kill_zone     : str
        mtf_aligned   : bool
        candle_time   : str  (ISO format)
        timeframe     : str
    """
    if timeframe is None:
        timeframe = config.DEFAULT_TIMEFRAME

    _load_artifacts(timeframe)

    model = _models[timeframe]
    calibrator_dict = _calibrators.get(timeframe)
    feature_list = _feature_lists.get(timeframe)

    # 1. Extract features
    features = build_features_single(df_1m, current_time)

    # 2. Align to expected feature list
    if feature_list is not None:
        feat_dict = features.to_dict()
        aligned = [feat_dict.get(f, 0.0) for f in feature_list]
        X = np.array([aligned])
    else:
        X = features.values.reshape(1, -1)

    # 3. Raw prediction (multiclass returns [n, num_classes])
    raw_probs = model.predict(X)  # shape: [1, num_classes] for multiclass

    if raw_probs.ndim == 2 and raw_probs.shape[1] >= 3:
        # Multiclass
        prob_vec = raw_probs[0]  # [num_classes]

        # 4. Calibrate
        if calibrator_dict is not None:
            from calibration import calibrate_probabilities
            cal_probs = calibrate_probabilities(raw_probs, calibrator_dict)
            prob_vec = cal_probs[0]

        # Normalize to sum to 1
        prob_vec = prob_vec / prob_vec.sum()

        pred_class = int(np.argmax(prob_vec))
        max_prob = float(prob_vec[pred_class])
        confidence = max_prob * 100

        prob_bullish = float(prob_vec[config.LABEL_BULLISH])
        prob_range = float(prob_vec[config.LABEL_RANGE])
        prob_bearish = float(prob_vec[config.LABEL_BEARISH])

        # Signal active: max probability > threshold
        signal_active = max_prob > config.CONFIDENCE_THRESHOLD

        direction = LABEL_NAMES.get(pred_class, "NO_SIGNAL")
        if not signal_active:
            direction = "NO_SIGNAL"
    else:
        # Legacy binary fallback
        raw_prob = float(raw_probs[0]) if raw_probs.ndim == 1 else float(raw_probs[0, 1])
        cal_prob = raw_prob
        if calibrator_dict is not None:
            from calibration import calibrate_probabilities
            cal_prob = float(calibrate_probabilities(np.array([raw_prob]), calibrator_dict)[0])

        confidence = abs(cal_prob - 0.5) * 200
        signal_active = cal_prob > config.CONFIDENCE_THRESHOLD or cal_prob < (1 - config.CONFIDENCE_THRESHOLD)

        if signal_active:
            direction = "BULLISH" if cal_prob > 0.5 else "BEARISH"
        else:
            direction = "NO_SIGNAL"

        prob_bullish = cal_prob
        prob_range = 0.0
        prob_bearish = 1.0 - cal_prob

    # 5. Extract metadata from features
    feat_dict_full = features.to_dict() if isinstance(features, pd.Series) else {}

    # Kill zone detection
    kz = "NONE"
    for zone_name in ["In_Asian_KZ", "In_London_KZ", "In_NY_KZ", "In_LdnClose_KZ"]:
        if feat_dict_full.get(zone_name, 0) == 1:
            kz = zone_name.replace("In_", "").replace("_KZ", "")
            break

    # MTF alignment
    mtf_1h = feat_dict_full.get("MTF_1h_trend", 0)
    mtf_4h = feat_dict_full.get("MTF_4h_trend", 0)
    mtf_daily = feat_dict_full.get("MTF_daily_trend", 0)
    if direction == "BULLISH":
        mtf_aligned = (mtf_1h > 0) and (mtf_4h > 0) and (mtf_daily > 0)
    elif direction == "BEARISH":
        mtf_aligned = (mtf_1h < 0) and (mtf_4h < 0) and (mtf_daily < 0)
    else:
        mtf_aligned = False

    result = {
        "direction": direction,
        "confidence": round(confidence, 1),
        "raw_prob": round(prob_bullish, 4),  # backward compat
        "prob_bullish": round(prob_bullish, 4),
        "prob_range": round(prob_range, 4),
        "prob_bearish": round(prob_bearish, 4),
        "signal_active": signal_active,
        "kill_zone": kz,
        "mtf_aligned": mtf_aligned,
        "candle_time": current_time.isoformat(),
        "timeframe": timeframe,
    }

    logger.info("Prediction [%s]: %s", timeframe, result)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("predict() function ready. Use from server.py or import directly.")
