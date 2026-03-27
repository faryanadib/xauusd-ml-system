"""Evaluation Module
====================
Comprehensive evaluation for 3-class (BULLISH/RANGE/BEARISH) classifier.
Supports per-timeframe reports and final test prediction CSV generation.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    log_loss,
)

import config
from labels import LABEL_NAMES

logger = logging.getLogger(__name__)


def accuracy_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> Dict:
    """
    For multiclass: compute accuracy on samples where max class probability > threshold/100.
    For binary (1D y_prob): legacy behavior with |P - 0.5| threshold.
    """
    if y_prob.ndim == 2:
        max_prob = y_prob.max(axis=1)
        high_conf = max_prob >= (threshold)
        n_signals = int(high_conf.sum())
        if n_signals == 0:
            return {"accuracy": np.nan, "n_signals": 0, "total_samples": len(y_true)}
        preds = y_prob[high_conf].argmax(axis=1)
        acc = accuracy_score(y_true[high_conf], preds)
    else:
        high_conf = np.abs(y_prob - 0.5) > (threshold - 0.5)
        n_signals = int(high_conf.sum())
        if n_signals == 0:
            return {"accuracy": np.nan, "n_signals": 0, "total_samples": len(y_true)}
        preds = (y_prob[high_conf] > 0.5).astype(int)
        acc = accuracy_score(y_true[high_conf], preds)

    return {"accuracy": acc, "n_signals": n_signals, "total_samples": len(y_true)}


def full_evaluation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prefix: str = "",
    thresholds: Optional[list] = None,
) -> Dict:
    """
    Full evaluation suite for 3-class or binary classification.

    Parameters
    ----------
    y_true : class labels (0, 1, 2 for 3-class)
    y_prob : probabilities - shape [n, num_classes] for multiclass, or [n] for binary
    prefix : string prefix for logging
    thresholds : confidence thresholds to evaluate

    Returns
    -------
    dict of all metrics.
    """
    if thresholds is None:
        thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    is_multiclass = y_prob.ndim == 2 and y_prob.shape[1] > 2

    if is_multiclass:
        preds = y_prob.argmax(axis=1)
        n_classes = y_prob.shape[1]
    else:
        preds = (y_prob > 0.5).astype(int) if y_prob.ndim == 1 else y_prob.argmax(axis=1)
        n_classes = 2

    results = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "n_samples": int(len(y_true)),
        "n_classes": n_classes,
    }

    # Per-class metrics
    target_names = [LABEL_NAMES.get(i, str(i)) for i in range(n_classes)]
    report = classification_report(
        y_true, preds, target_names=target_names, output_dict=True, zero_division=0
    )
    for cls_name in target_names:
        if cls_name in report:
            results[f"precision_{cls_name}"] = report[cls_name]["precision"]
            results[f"recall_{cls_name}"] = report[cls_name]["recall"]
            results[f"f1_{cls_name}"] = report[cls_name]["f1-score"]
            results[f"support_{cls_name}"] = report[cls_name]["support"]

    results["f1_macro"] = float(f1_score(y_true, preds, average="macro", zero_division=0))
    results["f1_weighted"] = float(f1_score(y_true, preds, average="weighted", zero_division=0))

    # Log loss
    try:
        if is_multiclass:
            results["log_loss"] = float(log_loss(y_true, y_prob))
        else:
            results["log_loss"] = float(log_loss(y_true, y_prob))
    except Exception:
        results["log_loss"] = float("nan")

    # Class distribution
    unique, counts = np.unique(y_true, return_counts=True)
    for u, c in zip(unique, counts):
        results[f"class_{int(u)}_count"] = int(c)

    # RANGE rate in predictions
    if is_multiclass:
        range_preds = (preds == config.LABEL_RANGE).sum()
        results["range_rate"] = float(range_preds / len(preds))
    else:
        results["range_rate"] = 0.0

    # Accuracy at confidence thresholds
    for thr in thresholds:
        at = accuracy_at_threshold(y_true, y_prob, thr)
        results[f"acc@{int(thr*100)}%"] = at["accuracy"]
        results[f"signals@{int(thr*100)}%"] = at["n_signals"]

    # Logging
    tag = f"[{prefix}] " if prefix else ""
    logger.info("%s" + "=" * 60, tag)
    logger.info("%sAccuracy      : %.4f", tag, results["accuracy"])
    logger.info("%sF1 (macro)    : %.4f", tag, results["f1_macro"])
    logger.info("%sF1 (weighted) : %.4f", tag, results["f1_weighted"])
    logger.info("%sLog Loss      : %.4f", tag, results.get("log_loss", 0))
    logger.info("%sSamples       : %d", tag, results["n_samples"])
    logger.info("%sRANGE rate    : %.1f%%", tag, results["range_rate"] * 100)
    for cls_name in target_names:
        logger.info(
            "%s  %s: P=%.3f R=%.3f F1=%.3f (n=%d)",
            tag, cls_name,
            results.get(f"precision_{cls_name}", 0),
            results.get(f"recall_{cls_name}", 0),
            results.get(f"f1_{cls_name}", 0),
            results.get(f"support_{cls_name}", 0),
        )
    logger.info(
        "%sClassification Report:\n%s",
        tag,
        classification_report(y_true, preds, target_names=target_names, zero_division=0),
    )
    logger.info("%s" + "=" * 60, tag)

    return results


def generate_prediction_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    candle_times: pd.DatetimeIndex,
    timeframe: str,
) -> pd.DataFrame:
    """
    Generate detailed prediction report as CSV.

    Parameters
    ----------
    y_true : array of true labels
    y_prob : array of predicted probabilities [n, 3]
    candle_times : DatetimeIndex of candle open times
    timeframe : timeframe string

    Returns
    -------
    pd.DataFrame with prediction details, also saved to reports/ directory.
    """
    n_classes = y_prob.shape[1] if y_prob.ndim == 2 else 2
    preds = y_prob.argmax(axis=1) if y_prob.ndim == 2 else (y_prob > 0.5).astype(int)
    max_probs = y_prob.max(axis=1) if y_prob.ndim == 2 else np.maximum(y_prob, 1 - y_prob)

    records = []
    for i in range(len(y_true)):
        rec = {
            "candle_open_time": candle_times[i].isoformat() if hasattr(candle_times[i], 'isoformat') else str(candle_times[i]),
            "predicted_label": LABEL_NAMES.get(int(preds[i]), str(preds[i])),
            "predicted_confidence": round(float(max_probs[i]) * 100, 1),
            "actual_label": LABEL_NAMES.get(int(y_true[i]), str(y_true[i])),
            "correct": bool(preds[i] == y_true[i]),
        }
        if n_classes >= 3 and y_prob.ndim == 2:
            rec["prob_bullish"] = round(float(y_prob[i, config.LABEL_BULLISH]), 4)
            rec["prob_range"] = round(float(y_prob[i, config.LABEL_RANGE]), 4)
            rec["prob_bearish"] = round(float(y_prob[i, config.LABEL_BEARISH]), 4)
        elif y_prob.ndim == 1:
            rec["prob_bullish"] = round(float(y_prob[i]), 4)
            rec["prob_range"] = 0.0
            rec["prob_bearish"] = round(float(1 - y_prob[i]), 4)
        records.append(rec)

    df = pd.DataFrame(records)

    # Save CSV
    out_path = config.report_file_for_tf(timeframe)
    df.to_csv(out_path, index=False)
    logger.info("Prediction report saved: %s (%d rows)", out_path, len(df))

    # Print summary
    win_rate = df["correct"].mean() * 100
    range_rate = (df["predicted_label"] == "RANGE").mean() * 100
    logger.info(
        "Report summary [%s]: win_rate=%.1f%%, RANGE_rate=%.1f%%, total=%d",
        timeframe, win_rate, range_rate, len(df),
    )

    return df


def print_timeframe_summary(tf_results: Dict[str, Dict]):
    """
    Print comparison table across all timeframes.

    Parameters
    ----------
    tf_results : dict mapping timeframe → evaluation results dict
    """
    logger.info("\n" + "=" * 80)
    logger.info("MULTI-TIMEFRAME COMPARISON SUMMARY")
    logger.info("=" * 80)
    header = f"{'TF':>5} | {'Acc':>6} | {'F1_mac':>6} | {'F1_wt':>6} | {'RANGE%':>6} | {'LogLoss':>7} | {'Samples':>7}"
    logger.info(header)
    logger.info("-" * 80)

    for tf in config.TIMEFRAMES:
        if tf in tf_results:
            r = tf_results[tf]
            logger.info(
                "%5s | %6.3f | %6.3f | %6.3f | %5.1f%% | %7.4f | %7d",
                tf,
                r.get("accuracy", 0),
                r.get("f1_macro", 0),
                r.get("f1_weighted", 0),
                r.get("range_rate", 0) * 100,
                r.get("log_loss", 0),
                r.get("n_samples", 0),
            )

    logger.info("=" * 80)


def evaluate_cpcv_distribution(cpcv_results: Dict) -> Dict:
    """Summarise CPCV result distribution and flag issues."""
    report = {
        "brier_mean": cpcv_results.get("brier_mean", 0),
        "brier_std": cpcv_results.get("brier_std", 0),
        "acc_mean": cpcv_results.get("acc_mean", 0),
        "acc_std": cpcv_results.get("acc_std", 0),
        "auc_mean": cpcv_results.get("auc_mean", 0),
    }

    warnings = []
    if cpcv_results.get("acc_std", 0) > 0.08:
        warnings.append(
            f"High CPCV accuracy variance (std={cpcv_results['acc_std']:.4f} > 0.08)."
        )
    if cpcv_results.get("acc_mean", 0) < 0.35:
        warnings.append(
            f"Low mean accuracy ({cpcv_results['acc_mean']:.4f}). Model may not be predictive."
        )

    report["warnings"] = warnings
    for w in warnings:
        logger.warning(w)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    # Test 3-class
    y = np.random.randint(0, 3, 500)
    p = np.random.dirichlet([1, 1, 1], 500)
    full_evaluation(y, p, prefix="TEST_3CLASS")
