"""
Training Pipeline
=================
Four modes:
  - prepare  : Build features + labels from raw CSV
  - baseline : Run CPCV with default hyperparameters
  - tune     : Optuna hyperparameter search
  - final    : Train final model using CPCV-determined optimal n_estimators,
               calibrate on Cal set, evaluate on Test set

Supports:
  - 3-class classification (BULLISH/RANGE/BEARISH)
  - Multi-timeframe training (1m, 15m, 1h, 4h, 1D)
  - Curriculum learning (2-phase: strong-move first, then fine-tune)
  - Feature importance regularization (anti-dominance)
  - Per-timeframe prediction report generation

Usage:
    python train.py prepare
    python train.py baseline
    python train.py tune
    python train.py final
    python train.py final --timeframes 15m 1h
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, log_loss
from tqdm import tqdm

import config
from cpcv import CPCV
from weights import compute_ewma_weights, apply_curriculum_weights
from labels import LABEL_NAMES

logger = logging.getLogger(__name__)


# =========================================================================
# Helpers
# =========================================================================

def _resolve_n_jobs(n_jobs: int) -> int:
    """Resolve n_jobs: -1 → all cores, else the given value."""
    if n_jobs == -1:
        return os.cpu_count() or 1
    return max(1, n_jobs)


def _load_prepared_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load pre-built features + labels from parquet/series files."""
    feat_path = config.DATA_DIR / "features.parquet"
    label_path = config.DATA_DIR / "labels.parquet"

    if not feat_path.exists() or not label_path.exists():
        raise FileNotFoundError(
            "Pre-built features/labels not found. Run:\n"
            "  python feature_builder.py   (builds features.parquet)\n"
            "  python labels.py            (builds labels)\n"
            "Or use the prepare_all() helper below."
        )

    X = pd.read_parquet(feat_path)
    y = pd.read_parquet(label_path).squeeze()
    return X, y


def prepare_all(data_path: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    End-to-end: load CSV → build features → build labels → align → save.
    """
    from data_loader import prepare_data
    from feature_builder import build_features
    from labels import build_labels, align_features_labels

    df_1m = prepare_data(data_path)

    # Build features (uses checkpoints by default)
    df_feat = build_features(df_1m)
    df_feat.to_parquet(config.DATA_DIR / "features.parquet")

    # Build labels (default 15m timeframe)
    candle_times = df_feat.index
    y_all = build_labels(df_1m, candle_times, atr_filter=config.ATR_FILTER_FRACTION,
                         timeframe=config.DEFAULT_TIMEFRAME)

    # Align
    X, y = align_features_labels(df_feat, y_all)

    # Save
    X.to_parquet(config.DATA_DIR / "features.parquet")
    y.to_frame().to_parquet(config.DATA_DIR / "labels.parquet")

    return X, y


def _get_labels_for_timeframe(
    df_1m: pd.DataFrame,
    df_features: pd.DataFrame,
    timeframe: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build labels for a specific timeframe and align with features."""
    from labels import build_labels, align_features_labels

    candle_times = df_features.index
    y_all = build_labels(df_1m, candle_times, atr_filter=config.ATR_FILTER_FRACTION,
                         timeframe=timeframe)
    X, y = align_features_labels(df_features, y_all)
    return X, y


# =========================================================================
# Feature dominance check + regularization (CHANGE 4)
# =========================================================================

def _check_and_enforce_dominance(
    model: lgb.LGBMClassifier,
    X_val: pd.DataFrame,
    feature_names: List[str],
) -> Tuple[float, bool]:
    """
    Check feature dominance using split-based importance.
    Returns (dominance_pct, is_over_limit).
    """
    imp = model.feature_importances_
    total = imp.sum()
    if total == 0:
        return 0.0, False

    pct = (imp / total) * 100
    max_pct = float(pct.max())
    max_idx = int(np.argmax(pct))
    max_name = feature_names[max_idx] if max_idx < len(feature_names) else f"feature_{max_idx}"

    if max_pct > config.FEATURE_DOMINANCE_WARN_PCT:
        logger.warning(
            "Feature dominance WARNING: '%s' = %.1f%% of total importance (threshold: %d%%)",
            max_name, max_pct, config.FEATURE_DOMINANCE_WARN_PCT,
        )

    is_over = max_pct > config.FEATURE_DOMINANCE_MAX_PCT
    return max_pct, is_over


def _train_with_dominance_control(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    weights_train: np.ndarray,
    params: dict,
    X_val: pd.DataFrame = None,
) -> lgb.LGBMClassifier:
    """
    Train model with feature dominance enforcement.
    If any single feature > 20% importance, retrain with reduced feature_fraction.
    Max 3 retries.
    """
    current_params = params.copy()
    feature_names = list(X_train.columns)

    for attempt in range(config.FEATURE_DOMINANCE_MAX_RETRIES + 1):
        model = lgb.LGBMClassifier(**current_params)
        model.fit(
            X_train, y_train,
            sample_weight=weights_train,
            callbacks=[lgb.log_evaluation(100)],
        )

        dominance_pct, is_over = _check_and_enforce_dominance(model, X_val or X_train, feature_names)
        logger.info("Dominance check (attempt %d): top feature = %.1f%%", attempt + 1, dominance_pct)

        if not is_over or attempt == config.FEATURE_DOMINANCE_MAX_RETRIES:
            if is_over:
                logger.warning(
                    "Feature dominance still %.1f%% after %d retries. Proceeding.",
                    dominance_pct, config.FEATURE_DOMINANCE_MAX_RETRIES,
                )
            logger.info("Final dominance ratio: %.1f%%", dominance_pct)
            return model

        # Reduce feature_fraction and retry
        new_ff = max(
            config.FEATURE_FRACTION_MIN,
            current_params.get("feature_fraction", 0.6) - config.FEATURE_FRACTION_REDUCTION,
        )
        logger.info(
            "Reducing feature_fraction from %.2f to %.2f (attempt %d/%d)",
            current_params.get("feature_fraction", 0.6), new_ff,
            attempt + 1, config.FEATURE_DOMINANCE_MAX_RETRIES,
        )
        current_params["feature_fraction"] = new_ff
        current_params["colsample_bytree"] = new_ff

    return model  # Should not reach here


# =========================================================================
# CPCV evaluation (shared by baseline & tune)
# =========================================================================

def run_cpcv(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    selected_features: Optional[List[str]] = None,
    verbose: bool = True,
    n_jobs: int = 1,
) -> Dict:
    """
    Run full CPCV and return distribution of metrics.
    Updated for multiclass.
    """
    if selected_features is not None:
        valid = [f for f in selected_features if f in X.columns]
        X = X[valid]
        logger.info("Using %d / %d selected features.", len(valid), len(selected_features))

    cv = CPCV()
    w_all = compute_ewma_weights(X.index)

    splits = list(cv.split(X))

    if n_jobs > 1:
        fold_results = cv.evaluate_parallel(
            X, y, w_all, params, splits, n_jobs=n_jobs, verbose=verbose,
        )
    else:
        fold_results = []
        split_iter = tqdm(splits, desc="CPCV folds", disable=not verbose)
        for i, (train_idx, test_idx) in enumerate(split_iter):
            res = _evaluate_single_fold(X, y, w_all, params, train_idx, test_idx, i, len(splits), verbose)
            fold_results.append(res)

    # Aggregate
    results = {
        "accuracies": [r["acc"] for r in fold_results],
        "fold_results": fold_results,
    }
    results["acc_mean"] = float(np.mean(results["accuracies"]))
    results["acc_std"] = float(np.std(results["accuracies"]))

    # Log loss aggregation
    logloss_scores = [r.get("logloss", np.nan) for r in fold_results]
    valid_ll = [l for l in logloss_scores if not np.isnan(l)]
    results["logloss_mean"] = float(np.mean(valid_ll)) if valid_ll else float("nan")
    results["logloss_std"] = float(np.std(valid_ll)) if valid_ll else 0.0

    # For backward compat, compute brier-like scores if available
    brier_scores = [r.get("brier", np.nan) for r in fold_results]
    valid_brier = [b for b in brier_scores if not np.isnan(b)]
    results["brier_mean"] = float(np.mean(valid_brier)) if valid_brier else float("nan")
    results["brier_std"] = float(np.std(valid_brier)) if valid_brier else 0.0

    auc_scores = [r.get("auc", 0.5) for r in fold_results]
    results["auc_mean"] = float(np.mean(auc_scores))

    # Acc@threshold
    acc_at_threshold = [r.get("acc_hc", np.nan) for r in fold_results]
    valid_at = [a for a in acc_at_threshold if not np.isnan(a)]
    results["acc_at_threshold_mean"] = float(np.mean(valid_at)) if valid_at else 0.0
    results["acc_at_threshold_std"] = float(np.std(valid_at)) if valid_at else 0.0
    results["signals_at_threshold"] = [r.get("signals_hc", 0) for r in fold_results]

    # Acc@60% for tune objective
    acc_at_60_scores = [r.get("acc_at_60", np.nan) for r in fold_results]
    valid_60 = [a for a in acc_at_60_scores if not np.isnan(a)]
    results["acc_at_60_mean"] = float(np.mean(valid_60)) if valid_60 else 0.5
    results["acc_at_60_std"] = float(np.std(valid_60)) if valid_60 else 0.0

    logger.info("=" * 60)
    logger.info("CPCV Summary (%d splits):", len(splits))
    logger.info("  Log Loss    : %.4f ± %.4f", results["logloss_mean"], results["logloss_std"])
    logger.info("  Accuracy    : %.4f ± %.4f", results["acc_mean"], results["acc_std"])
    logger.info("  Acc@60%%     : %.4f ± %.4f", results["acc_at_60_mean"], results["acc_at_60_std"])
    logger.info("=" * 60)

    return results


def run_cpcv_with_early_stopping(
    X: pd.DataFrame,
    y: pd.Series,
    weights: np.ndarray,
    params: dict,
    n_jobs: int = -1,
    early_stopping_rounds: int = 50,
) -> List[Dict]:
    """
    Run CPCV splits on Train data with early stopping to determine optimal n_estimators.
    """
    cv = CPCV()
    splits = list(cv.split(X))

    logger.info("Running CPCV with early stopping to determine optimal n_estimators...")
    logger.info("  Using %d folds, early_stopping_rounds=%d, max n_estimators=%d",
                len(splits), early_stopping_rounds, params.get("n_estimators", "N/A"))

    fold_results = cv.evaluate_parallel(
        X, y, weights, params, splits,
        n_jobs=n_jobs, verbose=True,
        use_early_stopping=True,
        early_stopping_rounds=early_stopping_rounds,
    )

    for r in fold_results:
        logger.info("  Fold %d: best_iteration=%d, Acc=%.4f",
                     r["fold_i"] + 1, r["best_iteration"], r["acc"])

    return fold_results


def _evaluate_single_fold(
    X, y, w_all, params, train_idx, test_idx, fold_i, total_folds, verbose,
):
    """Evaluate one CPCV fold – returns a dict of metrics (sequential mode)."""
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    w_train = w_all[train_idx]

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        sample_weight=w_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.log_evaluation(0)],
    )

    proba = model.predict_proba(X_test)
    preds = proba.argmax(axis=1)
    acc = accuracy_score(y_test, preds)

    try:
        ll = log_loss(y_test, proba)
    except Exception:
        ll = float("nan")

    # High confidence: max probability > threshold
    max_probs = proba.max(axis=1)
    high_conf = max_probs >= config.CONFIDENCE_THRESHOLD
    if high_conf.sum() > 0:
        preds_hc = proba[high_conf].argmax(axis=1)
        acc_hc = accuracy_score(y_test.values[high_conf], preds_hc)
    else:
        acc_hc = np.nan

    # Acc@60%
    high_conf_60 = max_probs >= 0.6
    if high_conf_60.sum() > 0:
        acc_at_60 = accuracy_score(y_test.values[high_conf_60], proba[high_conf_60].argmax(axis=1))
    else:
        acc_at_60 = np.nan

    if verbose:
        logger.info(
            "Split %2d/%d: LogLoss=%.4f  Acc=%.4f  Acc@60%%=%.4f (%d signals)",
            fold_i + 1, total_folds, ll, acc,
            acc_at_60 if not np.isnan(acc_at_60) else 0.0,
            int(high_conf_60.sum()),
        )

    return {
        "brier": float("nan"),  # Not applicable for multiclass
        "logloss": ll,
        "acc": acc,
        "auc": 0.5,  # Not directly applicable for multiclass without OVR
        "acc_hc": acc_hc,
        "signals_hc": int(high_conf.sum()),
        "acc_at_60": acc_at_60,
        "probs": proba,
        "y_true": y_test.values,
        "fold_i": fold_i,
    }


# =========================================================================
# MODE: baseline
# =========================================================================

def run_baseline(X: pd.DataFrame, y: pd.Series, n_jobs: int = 1) -> Dict:
    """Run CPCV with default hyperparameters."""
    logger.info("=== BASELINE MODE ===")
    params = config.LGBM_BASELINE_PARAMS.copy()
    results = run_cpcv(X, y, params, n_jobs=n_jobs)
    return results


# =========================================================================
# MODE: tune (Optuna)
# =========================================================================

def run_tune(
    X: pd.DataFrame,
    y: pd.Series,
    selected_features: Optional[List[str]] = None,
    n_trials: int = config.OPTUNA_N_TRIALS,
    timeout: int = config.OPTUNA_TIMEOUT,
    n_jobs: int = 1,
) -> Dict:
    """
    Optuna hyperparameter search.
    Objective: minimise logloss_mean + 0.5*logloss_std - 0.3*acc_at_60_mean.
    """
    import optuna

    logger.info("=== TUNE MODE === (trials=%d, timeout=%ds, n_jobs=%d)", n_trials, timeout, n_jobs)

    best_result = {"score": 1e9, "params": {}}

    def objective(trial: optuna.Trial) -> float:
        ss = config.OPTUNA_SEARCH_SPACE
        params = config.LGBM_BASELINE_PARAMS.copy()
        params.update({
            "num_leaves": trial.suggest_int("num_leaves", *ss["num_leaves"]),
            "learning_rate": trial.suggest_float("learning_rate", *ss["learning_rate"], log=True),
            "n_estimators": trial.suggest_int("n_estimators", *ss["n_estimators"], step=50),
            "max_depth": trial.suggest_int("max_depth", *ss["max_depth"]),
            "min_child_samples": trial.suggest_int("min_child_samples", *ss["min_child_samples"]),
            "subsample": trial.suggest_float("subsample", *ss["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *ss["colsample_bytree"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *ss["reg_alpha"], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", *ss["reg_lambda"], log=True),
        })

        results = run_cpcv(X, y, params, selected_features=selected_features, verbose=False, n_jobs=1)

        score = results["logloss_mean"] + 0.5 * results["logloss_std"] - 0.3 * results["acc_at_60_mean"]

        if score < best_result["score"]:
            best_result["score"] = score
            best_result["params"] = params
            best_result["results"] = results

        return score

    study = optuna.create_study(direction="minimize")
    optuna_n_jobs = min(n_jobs, n_trials) if n_jobs > 1 else 1
    study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=optuna_n_jobs, show_progress_bar=True)

    logger.info("Best trial: %s", study.best_trial.params)
    logger.info("Best score: %.4f", study.best_value)

    # Save best params
    best_params_path = config.MODELS_DIR / "best_params.json"
    with open(best_params_path, "w") as f:
        serializable = {
            k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
            for k, v in best_result["params"].items()
        }
        json.dump(serializable, f, indent=2)
    logger.info("Saved best params to %s", best_params_path)

    return best_result


# =========================================================================
# MODE: final (with multi-timeframe + curriculum)
# =========================================================================

def _train_single_timeframe(
    X: pd.DataFrame,
    y: pd.Series,
    df_1m: pd.DataFrame,
    timeframe: str,
    params: dict,
    n_jobs: int = -1,
):
    """
    Train final model for a single timeframe.
    Implements 2-phase curriculum learning if enabled.
    """
    from calibration import calibrate_model, save_calibrator
    from evaluate import full_evaluation, generate_prediction_report
    from labels import compute_move_strength
    from shap_analysis import check_feature_dominance

    logger.info("=" * 70)
    logger.info("TRAINING TIMEFRAME: %s", timeframe)
    logger.info("=" * 70)

    # Re-label for this timeframe if not default
    if timeframe != config.DEFAULT_TIMEFRAME:
        X_tf, y_tf = _get_labels_for_timeframe(df_1m, X, timeframe)
    else:
        X_tf, y_tf = X.copy(), y.copy()

    if len(X_tf) == 0:
        logger.warning("No samples for timeframe %s, skipping.", timeframe)
        return None

    # Feature selection
    selected_features = None
    feat_file = config.features_file_for_tf(timeframe)
    if feat_file.exists():
        with open(feat_file) as f:
            selected_features = json.load(f)
    elif config.FEATURE_LIST_FILE.exists():
        with open(config.FEATURE_LIST_FILE) as f:
            selected_features = json.load(f)

    if selected_features is not None:
        valid = [f for f in selected_features if f in X_tf.columns]
        if valid:
            X_tf = X_tf[valid]
            logger.info("Using %d selected features for %s", len(valid), timeframe)

    # Ensure n_estimators is at least 1000
    if params.get("n_estimators", 0) < 1000:
        params["n_estimators"] = 1000

    # =========================================================================
    # Step 1: Chronological split: Train | Cal | Test
    # =========================================================================
    n = len(X_tf)
    test_start = int(n * 0.90)
    cal_start = int(test_start * (1 - config.CALIBRATION_HOLDOUT_FRAC))

    X_train = X_tf.iloc[:cal_start]
    y_train = y_tf.iloc[:cal_start]
    X_cal = X_tf.iloc[cal_start:test_start]
    y_cal = y_tf.iloc[cal_start:test_start]
    X_test = X_tf.iloc[test_start:]
    y_test = y_tf.iloc[test_start:]

    logger.info("Split sizes [%s]: Train=%d, Cal=%d, Test=%d", timeframe, len(X_train), len(X_cal), len(X_test))

    # Compute move tiers for curriculum learning
    move_tiers = compute_move_strength(df_1m, timeframe, X_train.index)
    # Align move_tiers with X_train index
    move_tiers = move_tiers.reindex(X_train.index).fillna("weak")

    # EWMA weights
    weights_train = compute_ewma_weights(X_train.index)

    # =========================================================================
    # Curriculum Learning
    # =========================================================================
    if config.CURRICULUM_PHASE1_ONLY_STRONG:
        logger.info("=== CURRICULUM PHASE 1: Strong-move candles only ===")

        strong_mask = move_tiers == "strong"
        n_strong = strong_mask.sum()
        logger.info("Phase 1 subset: %d strong candles out of %d total (%.1f%%)",
                     n_strong, len(X_train), n_strong / len(X_train) * 100)

        if n_strong > 100:
            X_phase1 = X_train[strong_mask]
            y_phase1 = y_train[strong_mask]
            w_phase1 = weights_train[strong_mask.values]

            # Log class distribution
            for cls in range(config.NUM_CLASSES):
                cnt = (y_phase1 == cls).sum()
                logger.info("  Phase 1 class %d (%s): %d (%.1f%%)",
                           cls, LABEL_NAMES.get(cls, "?"), cnt, cnt / len(y_phase1) * 100)

            # CPCV early stopping on Phase 1 subset
            params_cpcv = params.copy()
            params_cpcv["n_estimators"] = max(params.get("n_estimators", 1000), 3000)

            cpcv_results = run_cpcv_with_early_stopping(
                X_phase1, y_phase1, w_phase1, params_cpcv,
                n_jobs=n_jobs, early_stopping_rounds=50,
            )
            best_iters = [r["best_iteration"] for r in cpcv_results]
            optimal_n1 = max(int(np.mean(best_iters)), 100)
            logger.info("Phase 1 optimal n_estimators: %d", optimal_n1)

            # Train Phase 1 model
            params_p1 = params.copy()
            params_p1["n_estimators"] = optimal_n1

            model_p1 = _train_with_dominance_control(X_phase1, y_phase1, w_phase1, params_p1, X_cal)

            # Save Phase 1 checkpoint
            p1_path = config.model_phase1_file_for_tf(timeframe)
            model_p1.booster_.save_model(str(p1_path))
            logger.info("Phase 1 model saved to %s", p1_path)

            # SHAP dominance check on Phase 1
            dominance = check_feature_dominance(model_p1, X_cal, list(X_phase1.columns))
            logger.info("Phase 1 SHAP dominance: %.1f%%", dominance)

            # =========================================================================
            # Phase 2: Fine-tune on full dataset with curriculum weights
            # =========================================================================
            logger.info("=== CURRICULUM PHASE 2: Fine-tune on full dataset ===")

            curriculum_weights = apply_curriculum_weights(weights_train, move_tiers)

            # Log class distribution for full dataset
            for cls in range(config.NUM_CLASSES):
                cnt = (y_train == cls).sum()
                logger.info("  Phase 2 class %d (%s): %d (%.1f%%)",
                           cls, LABEL_NAMES.get(cls, "?"), cnt, cnt / len(y_train) * 100)

            params_p2 = params.copy()
            params_p2["learning_rate"] = params.get("learning_rate", 0.05) * 0.3
            params_p2["n_estimators"] = max(int(optimal_n1 * 0.4), 50)
            logger.info("Phase 2: lr=%.4f, n_estimators=%d, init_model from Phase 1",
                        params_p2["learning_rate"], params_p2["n_estimators"])

            model = lgb.LGBMClassifier(**params_p2)
            model.fit(
                X_train, y_train,
                sample_weight=curriculum_weights,
                init_model=str(p1_path),
                callbacks=[lgb.log_evaluation(100)],
            )
        else:
            logger.warning("Too few strong candles (%d) for Phase 1. Training on full dataset.", n_strong)
            curriculum_weights = apply_curriculum_weights(weights_train, move_tiers)
            model = _train_full_with_cpcv(X_train, y_train, curriculum_weights, params, n_jobs)
    else:
        # No curriculum: train on full dataset with curriculum weights only
        logger.info("Curriculum Phase 1 disabled. Training on full dataset with curriculum weights.")
        curriculum_weights = apply_curriculum_weights(weights_train, move_tiers)
        model = _train_full_with_cpcv(X_train, y_train, curriculum_weights, params, n_jobs)

    # =========================================================================
    # Feature dominance check on final model
    # =========================================================================
    dominance = check_feature_dominance(model, X_cal, list(X_train.columns))
    logger.info("Final model SHAP dominance [%s]: %.1f%%", timeframe, dominance)

    # =========================================================================
    # Calibration on Cal set
    # =========================================================================
    cal_proba = model.predict_proba(X_cal)
    calibrator_result = calibrate_model(y_cal.values, cal_proba)
    cal_path = config.calibrator_file_for_tf(timeframe)
    save_calibrator(calibrator_result, cal_path)

    # =========================================================================
    # Save model and features
    # =========================================================================
    model_path = config.model_file_for_tf(timeframe)
    model.booster_.save_model(str(model_path))
    logger.info("Model saved to %s", model_path)

    feature_list = list(X_train.columns)
    feat_out = config.features_file_for_tf(timeframe)
    with open(feat_out, "w") as f:
        json.dump(feature_list, f)
    logger.info("Feature list saved to %s (%d features)", feat_out, len(feature_list))

    # =========================================================================
    # Test set evaluation + report generation
    # =========================================================================
    test_proba_raw = model.predict_proba(X_test)

    # Apply calibration
    from calibration import calibrate_probabilities, load_calibrator as _load_cal
    cal_obj = _load_cal(cal_path)
    method = cal_obj.get("method", "unknown")
    if method == "multiclass_platt":
        test_proba_cal = calibrate_probabilities(test_proba_raw, cal_obj)
    else:
        test_proba_cal = test_proba_raw

    eval_results = full_evaluation(y_test.values, test_proba_cal, prefix=f"FINAL_TEST_{timeframe}")

    # Generate prediction report CSV
    generate_prediction_report(
        y_true=y_test.values,
        y_prob=test_proba_cal,
        candle_times=y_test.index,
        timeframe=timeframe,
    )

    return eval_results


def _train_full_with_cpcv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    weights: np.ndarray,
    params: dict,
    n_jobs: int,
) -> lgb.LGBMClassifier:
    """Train on full training set with CPCV-determined n_estimators."""
    params_cpcv = params.copy()
    params_cpcv["n_estimators"] = max(params.get("n_estimators", 1000), 3000)

    cpcv_results = run_cpcv_with_early_stopping(
        X_train, y_train, weights, params_cpcv,
        n_jobs=n_jobs, early_stopping_rounds=50,
    )

    best_iterations = [r["best_iteration"] for r in cpcv_results]
    optimal_n = max(int(np.mean(best_iterations)), 100)
    logger.info("CPCV optimal n_estimators: %d", optimal_n)

    params_final = params.copy()
    params_final["n_estimators"] = optimal_n

    model = _train_with_dominance_control(X_train, y_train, weights, params_final)
    return model


def run_final(
    X: pd.DataFrame,
    y: pd.Series,
    params: Optional[dict] = None,
    selected_features: Optional[List[str]] = None,
    n_jobs: int = -1,
    timeframes: Optional[List[str]] = None,
    df_1m: pd.DataFrame = None,
) -> dict:
    """
    Train final models for all specified timeframes.

    Returns dict of per-timeframe evaluation results.
    """
    from evaluate import print_timeframe_summary

    logger.info("=== FINAL MODE ===")

    if timeframes is None:
        timeframes = config.TIMEFRAMES

    # Load best params if not provided
    if params is None:
        best_params_path = config.MODELS_DIR / "best_params.json"
        if best_params_path.exists():
            with open(best_params_path) as f:
                params = json.load(f)
            logger.info("Loaded best params from %s", best_params_path)
        else:
            logger.warning("No best_params.json found – using baseline params.")
            params = config.LGBM_BASELINE_PARAMS.copy()

    # Ensure multiclass params
    params["objective"] = "multiclass"
    params["metric"] = "multi_logloss"
    params["num_class"] = config.NUM_CLASSES

    # Load 1m data if needed for multi-timeframe labeling
    if df_1m is None:
        try:
            from data_loader import prepare_data
            df_1m = prepare_data()
        except Exception:
            logger.warning("Could not load 1m data. Multi-timeframe labeling may fail.")
            df_1m = None

    tf_results = {}
    for tf in timeframes:
        try:
            result = _train_single_timeframe(X, y, df_1m, tf, params.copy(), n_jobs)
            if result is not None:
                tf_results[tf] = result
        except Exception as e:
            logger.error("Training failed for timeframe %s: %s", tf, e, exc_info=True)

    # Print multi-timeframe comparison
    if tf_results:
        print_timeframe_summary(tf_results)

    return tf_results


# =========================================================================
# CLI
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="XAUUSD ML Training Pipeline")
    parser.add_argument(
        "mode",
        choices=["baseline", "tune", "final", "prepare"],
        help="Training mode: baseline | tune | final | prepare (build features+labels)",
    )
    parser.add_argument("--data", type=str, default=None, help="Path to 1m CSV")
    parser.add_argument(
        "--n-jobs", type=int, default=config.N_JOBS,
        help="Number of CPU cores to use (-1 = all cores, default from config).",
    )
    parser.add_argument(
        "--timeframes", nargs="+", default=None,
        help="Timeframes to train (e.g. 15m 1h 4h). Default: all.",
    )
    args = parser.parse_args()

    n_jobs = _resolve_n_jobs(args.n_jobs)
    logger.info("Using %d CPU core(s) for parallel processing.", n_jobs)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.LOGS_DIR / "train.log"),
        ],
    )

    if args.mode == "prepare":
        data_path = Path(args.data) if args.data else None
        X, y = prepare_all(data_path)
        logger.info("Prepared %d samples × %d features.", len(X), X.shape[1])
        return

    try:
        X, y = _load_prepared_data()
    except FileNotFoundError:
        logger.info("Pre-built data not found – running prepare_all()...")
        data_path = Path(args.data) if args.data else None
        X, y = prepare_all(data_path)

    if args.mode == "baseline":
        run_baseline(X, y, n_jobs=n_jobs)
    elif args.mode == "tune":
        sel = None
        if config.FEATURE_LIST_FILE.exists():
            with open(config.FEATURE_LIST_FILE) as f:
                sel = json.load(f)
        run_tune(X, y, selected_features=sel, n_jobs=n_jobs)
    elif args.mode == "final":
        # Load 1m data for multi-timeframe
        try:
            from data_loader import prepare_data
            data_path = Path(args.data) if args.data else None
            df_1m = prepare_data(data_path)
        except Exception:
            df_1m = None
        run_final(X, y, n_jobs=n_jobs, timeframes=args.timeframes, df_1m=df_1m)


if __name__ == "__main__":
    main()
