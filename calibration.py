"""Probability Calibration Module
===================================
Handles both multiclass (3-class) and legacy binary calibration.
For multiclass, uses per-class Platt scaling (LogisticRegression OvR).
"""

import logging
import pickle
from typing import Optional, Union

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

import config

logger = logging.getLogger(__name__)


def calibrate_model(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
) -> dict:
    """
    Fit calibrators on held-out calibration data.

    For multiclass (y_prob_raw has shape [n, num_classes]):
      Uses LogisticRegression on raw softmax outputs.
    For binary (y_prob_raw is 1D):
      Tries both Platt Scaling and Isotonic Regression, selects the best.

    Parameters
    ----------
    y_true : array-like of class labels
    y_prob_raw : array-like, shape [n] for binary or [n, num_classes] for multiclass

    Returns
    -------
    dict with keys 'calibrator', 'method', and 'num_classes'.
    """
    is_multiclass = y_prob_raw.ndim == 2 and y_prob_raw.shape[1] > 2

    if is_multiclass:
        return _calibrate_multiclass(y_true, y_prob_raw)
    else:
        return _calibrate_binary(y_true, y_prob_raw)


def _calibrate_multiclass(y_true: np.ndarray, y_prob_raw: np.ndarray) -> dict:
    """Calibrate multiclass probabilities using LogisticRegression on raw probs."""
    n_classes = y_prob_raw.shape[1]
    logloss_before = log_loss(y_true, y_prob_raw)
    logger.info("Log-loss BEFORE calibration: %.4f", logloss_before)

    calibrator = LogisticRegression(
        max_iter=1000, solver='lbfgs', C=1.0
    )
    calibrator.fit(y_prob_raw, y_true)
    probs_cal = calibrator.predict_proba(y_prob_raw)
    logloss_after = log_loss(y_true, probs_cal)

    logger.info("Log-loss AFTER calibration: %.4f (Δ=%.4f)", logloss_after, logloss_before - logloss_after)
    logger.info("Selected MULTICLASS PLATT calibration (%d classes)", n_classes)

    return {"calibrator": calibrator, "method": "multiclass_platt", "num_classes": n_classes}


def _calibrate_binary(y_true: np.ndarray, y_prob_raw: np.ndarray) -> dict:
    """Legacy binary calibration: tries Platt and Isotonic."""
    if y_prob_raw.ndim == 2:
        y_prob_raw = y_prob_raw[:, 1]

    brier_before = brier_score_loss(y_true, y_prob_raw)
    logger.info("Brier Score BEFORE calibration: %.4f", brier_before)

    # Method 1: Platt Scaling
    platt_calibrator = LogisticRegression(max_iter=1000, solver='lbfgs')
    platt_calibrator.fit(y_prob_raw.reshape(-1, 1), y_true)
    probs_platt = platt_calibrator.predict_proba(y_prob_raw.reshape(-1, 1))[:, 1]
    brier_platt = brier_score_loss(y_true, probs_platt)

    # Method 2: Isotonic
    iso_calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso_calibrator.fit(y_prob_raw, y_true)
    probs_iso = iso_calibrator.predict(y_prob_raw)
    brier_iso = brier_score_loss(y_true, probs_iso)

    if brier_iso < brier_platt:
        calibrator, method, brier_after = iso_calibrator, "isotonic", brier_iso
    else:
        calibrator, method, brier_after = platt_calibrator, "platt", brier_platt

    logger.info("Selected %s (Brier: %.4f → %.4f)", method.upper(), brier_before, brier_after)
    return {"calibrator": calibrator, "method": method, "num_classes": 2}


def save_calibrator(calibrator_dict: Union[dict, IsotonicRegression], path=None):
    """Persist calibrator to disk."""
    path = path or config.CALIBRATOR_FILE
    if not isinstance(calibrator_dict, dict):
        calibrator_dict = {"calibrator": calibrator_dict, "method": "isotonic", "num_classes": 2}
    with open(path, "wb") as f:
        pickle.dump(calibrator_dict, f)
    logger.info("Calibrator saved to %s (method=%s)", path, calibrator_dict.get("method", "unknown"))


def load_calibrator(path=None):
    """Load calibrator from disk."""
    path = path or config.CALIBRATOR_FILE
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        obj = {"calibrator": obj, "method": "isotonic", "num_classes": 2}
    logger.info("Calibrator loaded from %s (method=%s)", path, obj.get("method", "unknown"))
    return obj


def calibrate_probabilities(
    y_prob_raw: np.ndarray,
    calibrator_dict: Optional[dict] = None,
) -> np.ndarray:
    """
    Apply calibration to raw probabilities.

    For multiclass: expects y_prob_raw shape [n, num_classes], returns [n, num_classes].
    For binary: expects y_prob_raw shape [n] or [n, 2], returns [n].
    """
    if calibrator_dict is None:
        calibrator_dict = load_calibrator()

    if isinstance(calibrator_dict, dict):
        calibrator = calibrator_dict["calibrator"]
        method = calibrator_dict.get("method", "isotonic")
        num_classes = calibrator_dict.get("num_classes", 2)
    else:
        calibrator = calibrator_dict
        method = "isotonic"
        num_classes = 2

    if method == "multiclass_platt":
        # Input: [n, num_classes] → Output: [n, num_classes]
        return calibrator.predict_proba(y_prob_raw)
    elif method == "platt":
        if y_prob_raw.ndim == 1:
            return calibrator.predict_proba(y_prob_raw.reshape(-1, 1))[:, 1]
        else:
            return calibrator.predict_proba(y_prob_raw[:, 1].reshape(-1, 1))[:, 1]
    else:
        # isotonic
        if y_prob_raw.ndim == 2:
            y_prob_raw = y_prob_raw[:, 1]
        return calibrator.predict(y_prob_raw)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    # Test multiclass
    y = np.random.randint(0, 3, 1000)
    p = np.random.dirichlet([1, 1, 1], 1000)
    result = calibrate_model(y, p)
    print(f"Selected method: {result['method']}")
