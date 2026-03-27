"""
Combinatorial Purged K-Fold Cross-Validation (CPCV)
====================================================
Implementation based on Marcos Lopez de Prado's methodology.

Generates C(N, k) unique train/test splits with purging and embargoing
to prevent data leakage in time-series financial data.

Default: N=6 groups, k=2 test → C(6,2) = 15 splits.
"""

import logging
from itertools import combinations
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def _evaluate_fold(
    X_values: np.ndarray,
    y_values: np.ndarray,
    w_all: np.ndarray,
    params: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold_i: int,
    total_folds: int,
    feature_names: List[str],
    confidence_threshold: float,
    use_early_stopping: bool = False,
    early_stopping_rounds: int = 50,
) -> Dict:
    """
    Evaluate a single CPCV fold.  Designed to be called from joblib.Parallel
    (all arguments are pickle-safe numpy arrays / plain dicts).

    Parameters
    ----------
    use_early_stopping : bool
        If True, use early stopping on the test fold to determine best_iteration.
        Used by run_cpcv_with_early_stopping() to find optimal n_estimators.
    early_stopping_rounds : int
        Number of rounds for early stopping patience.
    """
    import lightgbm as lgb
    from sklearn.metrics import brier_score_loss, accuracy_score, roc_auc_score

    X_train = pd.DataFrame(X_values[train_idx], columns=feature_names)
    X_test = pd.DataFrame(X_values[test_idx], columns=feature_names)
    y_train = y_values[train_idx]
    y_test = y_values[test_idx]
    w_train = w_all[train_idx]

    model = lgb.LGBMClassifier(**params)

    callbacks = [lgb.log_evaluation(0)]
    if use_early_stopping:
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    model.fit(
        X_train, y_train,
        sample_weight=w_train,
        eval_set=[(X_test, y_test)],
        callbacks=callbacks,
    )

    proba = model.predict_proba(X_test)
    is_multiclass = proba.ndim == 2 and proba.shape[1] > 2

    if is_multiclass:
        preds = proba.argmax(axis=1)
        max_probs = proba.max(axis=1)
    else:
        if proba.ndim == 2:
            proba_1d = proba[:, 1]
        else:
            proba_1d = proba
        preds = (proba_1d > 0.5).astype(int)
        max_probs = np.maximum(proba_1d, 1 - proba_1d)

    acc = accuracy_score(y_test, preds)

    # Log loss
    try:
        from sklearn.metrics import log_loss as _log_loss
        ll = _log_loss(y_test, proba)
    except Exception:
        ll = float("nan")

    # Brier (only for binary)
    if not is_multiclass:
        brier = brier_score_loss(y_test, proba_1d)
    else:
        brier = float("nan")

    try:
        if not is_multiclass:
            auc = roc_auc_score(y_test, proba_1d)
        else:
            auc = 0.5
    except ValueError:
        auc = 0.5

    # High confidence: max probability > threshold
    high_conf = max_probs >= confidence_threshold
    if high_conf.sum() > 0:
        if is_multiclass:
            preds_hc = proba[high_conf].argmax(axis=1)
        else:
            preds_hc = (proba_1d[high_conf] > 0.5).astype(int)
        acc_hc = accuracy_score(y_test[high_conf], preds_hc)
    else:
        acc_hc = float("nan")

    # Acc@60%
    high_conf_60 = max_probs >= 0.6
    if high_conf_60.sum() > 0:
        if is_multiclass:
            preds_60 = proba[high_conf_60].argmax(axis=1)
        else:
            preds_60 = (proba_1d[high_conf_60] > 0.5).astype(int)
        acc_at_60 = accuracy_score(y_test[high_conf_60], preds_60)
    else:
        acc_at_60 = float("nan")

    result = {
        "fold_i": fold_i,
        "brier": brier,
        "logloss": ll,
        "acc": acc,
        "auc": auc,
        "acc_hc": acc_hc,
        "signals_hc": int(high_conf.sum()),
        "acc_at_60": acc_at_60,
        "probs": proba,
        "y_true": y_test,
    }

    # Include best_iteration if early stopping was used
    if use_early_stopping and hasattr(model, 'best_iteration_'):
        result["best_iteration"] = model.best_iteration_
    else:
        result["best_iteration"] = params.get("n_estimators", 500)

    return result


class CPCV:
    """
    Combinatorial Purged K-Fold Cross-Validation.

    Parameters
    ----------
    n_splits : int
        Number of groups to divide the data into (N).
    k_test : int
        Number of groups used as test set per split (k).
    purge_bars : int
        Number of bars to purge between train and test blocks.
    embargo_bars : int
        Number of bars to embargo after each test block.
    """

    def __init__(
        self,
        n_splits: int = config.CPCV_N_SPLITS,
        k_test: int = config.CPCV_K_TEST,
        purge_bars: int = config.CPCV_PURGE_BARS,
        embargo_bars: int = config.CPCV_EMBARGO_BARS,
    ):
        self.n_splits = n_splits
        self.k_test = k_test
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars

        # Total number of unique splits
        self.n_combinations = self._comb(n_splits, k_test)
        logger.info(
            "CPCV initialized: N=%d, k=%d → %d splits, purge=%d, embargo=%d",
            n_splits, k_test, self.n_combinations, purge_bars, embargo_bars,
        )

    @staticmethod
    def _comb(n: int, k: int) -> int:
        """Compute C(n, k)."""
        from math import comb
        return comb(n, k)

    def split(
        self, X: pd.DataFrame
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate train/test index arrays for each CPCV split.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (sorted chronologically).

        Yields
        ------
        (train_indices, test_indices) : Tuple[np.ndarray, np.ndarray]
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Divide into N roughly equal groups
        group_boundaries = np.array_split(indices, self.n_splits)
        group_starts = [g[0] for g in group_boundaries]
        group_ends = [g[-1] for g in group_boundaries]

        # Generate all C(N, k) combinations of test groups
        for combo_idx, test_groups in enumerate(
            combinations(range(self.n_splits), self.k_test)
        ):
            test_indices = np.concatenate(
                [group_boundaries[g] for g in test_groups]
            )

            # Build forbidden zone: test + purge + embargo
            forbidden = set(test_indices.tolist())

            for g in test_groups:
                g_start = group_starts[g]
                g_end = group_ends[g]

                # Purge: remove bars BEFORE test block start
                purge_start = max(0, g_start - self.purge_bars)
                for i in range(purge_start, g_start):
                    forbidden.add(i)

                # Embargo: remove bars AFTER test block end
                embargo_end = min(n_samples - 1, g_end + self.embargo_bars)
                for i in range(g_end + 1, embargo_end + 1):
                    forbidden.add(i)

            train_indices = np.array(
                [i for i in indices if i not in forbidden]
            )

            if len(train_indices) == 0 or len(test_indices) == 0:
                logger.warning(
                    "Split %d: empty train or test set – skipping.", combo_idx
                )
                continue

            yield train_indices, test_indices

    def evaluate_parallel(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        w_all: np.ndarray,
        params: dict,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        n_jobs: int = -1,
        verbose: bool = True,
        use_early_stopping: bool = False,
        early_stopping_rounds: int = 50,
    ) -> List[Dict]:
        """
        Evaluate all CPCV folds in parallel using joblib.

        Parameters
        ----------
        X, y : feature matrix and labels.
        w_all : EWMA sample weights for all rows.
        params : LightGBM parameters.
        splits : pre-computed list of (train_idx, test_idx). If None, computed.
        n_jobs : number of parallel workers (-1 = all cores).
        verbose : log per-fold results.
        use_early_stopping : bool
            If True, use early stopping in each fold to find best_iteration.
        early_stopping_rounds : int
            Patience for early stopping.

        Returns
        -------
        List[Dict]  results in chronological fold order.
        """
        from joblib import Parallel, delayed

        if splits is None:
            splits = list(self.split(X))

        total = len(splits)
        logger.info("Running %d CPCV folds in parallel (n_jobs=%d, early_stopping=%s).",
                     total, n_jobs, use_early_stopping)

        # Convert to numpy for safe pickling across processes
        X_values = X.values
        y_values = y.values
        feature_names = list(X.columns)
        threshold = config.CONFIDENCE_THRESHOLD

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_evaluate_fold)(
                X_values, y_values, w_all, params,
                train_idx, test_idx,
                i, total, feature_names, threshold,
                use_early_stopping, early_stopping_rounds,
            )
            for i, (train_idx, test_idx) in enumerate(splits)
        )

        # Sort by fold index to maintain chronological order
        results.sort(key=lambda r: r["fold_i"])

        if verbose:
            for r in results:
                bi_str = f"  best_iter={r['best_iteration']}" if use_early_stopping else ""
                logger.info(
                    "Split %2d/%d: Brier=%.4f  Acc=%.4f  AUC=%.4f  Acc@%.0f%%=%.4f (%d signals)%s",
                    r["fold_i"] + 1, total, r["brier"], r["acc"], r["auc"],
                    threshold * 100, r["acc_hc"], r["signals_hc"], bi_str,
                )

        return results

    def get_n_splits(self) -> int:
        """Return total number of CPCV splits."""
        return self.n_combinations

    def summary(self, X: pd.DataFrame) -> dict:
        """
        Print a summary of the CPCV splits.

        Returns
        -------
        dict with split statistics.
        """
        train_sizes = []
        test_sizes = []
        for train_idx, test_idx in self.split(X):
            train_sizes.append(len(train_idx))
            test_sizes.append(len(test_idx))

        stats = {
            "n_splits": len(train_sizes),
            "train_mean": int(np.mean(train_sizes)),
            "train_min": int(np.min(train_sizes)),
            "train_max": int(np.max(train_sizes)),
            "test_mean": int(np.mean(test_sizes)),
            "test_min": int(np.min(test_sizes)),
            "test_max": int(np.max(test_sizes)),
        }
        logger.info("CPCV Summary: %s", stats)
        return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # Quick demo with dummy data
    n = 10000
    X_dummy = pd.DataFrame(np.random.randn(n, 5), columns=list("ABCDE"))

    cv = CPCV()
    stats = cv.summary(X_dummy)
    print(stats)

    for i, (tr, te) in enumerate(cv.split(X_dummy)):
        print(f"Split {i}: train={len(tr)}, test={len(te)}")
