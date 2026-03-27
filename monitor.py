"""Live Performance Monitor & Drift Detection
================================================
Tracks live prediction accuracy, detects feature drift via KS test,
and triggers retrain alerts.
"""

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger(__name__)


class LiveMonitor:
    """
    Monitors live predictions against actual outcomes.

    Usage:
        monitor = LiveMonitor()
        monitor.log_outcome(candle_time, predicted_direction, actual_direction, confidence)
        report = monitor.get_report()
    """

    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = log_path or config.MONITOR_LOG
        self._ensure_log_file()

    def _ensure_log_file(self):
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "candle_time", "predicted", "actual",
                    "correct", "confidence", "raw_prob",
                ])

    def log_outcome(
        self,
        candle_time: str,
        predicted: str,
        actual: str,
        confidence: float,
        raw_prob: float = 0.0,
    ):
        """Log a prediction outcome."""
        correct = 1 if predicted == actual else 0
        row = [
            datetime.utcnow().isoformat(),
            candle_time,
            predicted,
            actual,
            correct,
            round(confidence, 2),
            round(raw_prob, 4),
        ]
        try:
            with open(self.log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)
        except Exception as e:
            logger.error("Failed to log outcome: %s", e)

    def get_report(self, last_n: Optional[int] = None) -> Dict:
        """Generate performance report from logged outcomes."""
        try:
            df = pd.read_csv(self.log_path)
        except Exception:
            return {"error": "No monitor data available."}

        if last_n is not None:
            df = df.tail(last_n)

        if df.empty:
            return {"error": "No data."}

        total = len(df)
        correct = df["correct"].sum()
        accuracy = correct / total if total > 0 else 0

        # Signal-only accuracy (where predicted != NO_SIGNAL)
        signals = df[df["predicted"] != "NO_SIGNAL"]
        signal_count = len(signals)
        signal_acc = signals["correct"].mean() if signal_count > 0 else 0

        report = {
            "total_predictions": total,
            "overall_accuracy": round(accuracy, 4),
            "signal_count": signal_count,
            "signal_accuracy": round(signal_acc, 4),
            "bullish_signals": int((signals["predicted"] == "BULLISH").sum()) if signal_count else 0,
            "bearish_signals": int((signals["predicted"] == "BEARISH").sum()) if signal_count else 0,
            "retrain_needed": False,
        }

        # Retrain trigger
        if signal_count >= config.RETRAIN_MIN_SIGNALS:
            if signal_acc < config.RETRAIN_ACCURACY_THRESHOLD:
                report["retrain_needed"] = True
                logger.warning(
                    "RETRAIN TRIGGER: Signal accuracy %.2f%% < %.2f%% over %d signals.",
                    signal_acc * 100,
                    config.RETRAIN_ACCURACY_THRESHOLD * 100,
                    signal_count,
                )

        return report


class DriftDetector:
    """
    Feature distribution drift detection using Kolmogorov-Smirnov test.

    Compares recent feature distributions against a reference (training) distribution.
    """

    def __init__(
        self,
        reference_features: Optional[pd.DataFrame] = None,
        ks_threshold: float = config.DRIFT_KS_THRESHOLD,
    ):
        self.reference = reference_features
        self.ks_threshold = ks_threshold
        self.drift_log_path = config.DRIFT_LOG

    def set_reference(self, df: pd.DataFrame):
        """Set reference distribution from training data."""
        self.reference = df
        logger.info("Drift reference set: %d samples × %d features", *df.shape)

    def check_drift(
        self,
        recent_features: pd.DataFrame,
        top_n: int = 20,
    ) -> Dict:
        """
        Run KS test on each feature between reference and recent data.

        Parameters
        ----------
        recent_features : pd.DataFrame  (recent production feature values)
        top_n : int  report top N drifted features

        Returns
        -------
        dict with drift results.
        """
        if self.reference is None:
            return {"error": "No reference distribution set."}

        common_cols = list(
            set(self.reference.columns) & set(recent_features.columns)
        )
        if not common_cols:
            return {"error": "No common features between reference and recent data."}

        ks_results = []
        drifted = []

        for col in common_cols:
            ref_vals = self.reference[col].dropna().values
            rec_vals = recent_features[col].dropna().values

            if len(ref_vals) < 10 or len(rec_vals) < 10:
                continue

            stat, pval = stats.ks_2samp(ref_vals, rec_vals)
            ks_results.append({"feature": col, "ks_stat": stat, "p_value": pval})

            if stat > self.ks_threshold:
                drifted.append(col)

        # Sort by KS stat descending
        ks_results.sort(key=lambda x: x["ks_stat"], reverse=True)

        result = {
            "features_checked": len(ks_results),
            "features_drifted": len(drifted),
            "drift_fraction": len(drifted) / max(len(ks_results), 1),
            "top_drifted": ks_results[:top_n],
            "alert": len(drifted) > len(ks_results) * 0.3,  # >30% features drifted
        }

        if result["alert"]:
            logger.warning(
                "DRIFT ALERT: %d / %d features drifted (%.1f%%).",
                len(drifted), len(ks_results),
                result["drift_fraction"] * 100,
            )

        # Log to file
        self._log_drift(result)

        return result

    def _log_drift(self, result: Dict):
        try:
            file_exists = self.drift_log_path.exists()
            with open(self.drift_log_path, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["timestamp", "features_checked", "features_drifted", "drift_fraction", "alert"])
                writer.writerow([
                    datetime.utcnow().isoformat(),
                    result["features_checked"],
                    result["features_drifted"],
                    round(result["drift_fraction"], 4),
                    result["alert"],
                ])
        except Exception as e:
            logger.error("Failed to log drift: %s", e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Demo
    monitor = LiveMonitor()
    print("Monitor initialized. Log path:", monitor.log_path)

    detector = DriftDetector()
    print("Drift detector initialized. KS threshold:", detector.ks_threshold)
