"""Metrics and model selection shared by the training scripts."""

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def load_split(path):
    """Load the ``split_tfidf.joblib`` file written by ``preprocessing.py``."""
    split = joblib.load(path)
    return split["X_train"], split["X_test"], np.asarray(split["y_train"]), np.asarray(split["y_test"])


def basic_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Accuracy, precision, recall, F1 and, when probabilities are given, ROC AUC."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None if y_proba is None else float(roc_auc_score(y_true, y_proba)),
    }


def select_best_run(runs: list[dict]) -> dict:
    """Pick the run with the best cross-validation score.

    The test set never takes part in the choice, so its metrics stay unbiased.
    """
    return max(runs, key=lambda run: run["cv_best_score"])
