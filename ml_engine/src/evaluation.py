"""Evaluation and training-only threshold selection helpers."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_optimal_threshold(
    y_true,
    probabilities,
    beta=1.0,
    min_threshold=0.05,
    max_threshold=0.95,
    num_steps=181,
):
    """Select the probability threshold maximizing F-beta on out-of-fold training predictions."""
    if beta <= 0:
        raise ValueError(f"beta must be positive; got {beta}")
    if not 0.0 <= min_threshold < max_threshold <= 1.0:
        raise ValueError("Require 0.0 <= min_threshold < max_threshold <= 1.0")

    y_array = np.asarray(y_true, dtype=int)
    prob_array = np.asarray(probabilities, dtype=float)
    candidates = np.linspace(min_threshold, max_threshold, num_steps)

    best_threshold = 0.50
    best_score = -1.0
    for threshold in candidates:
        preds = (prob_array >= threshold).astype(int)
        score = float(fbeta_score(y_array, preds, beta=beta, zero_division=0))
        # Prefer thresholds closer to 0.50 on exact ties for stability.
        if score > best_score or (
            np.isclose(score, best_score) and abs(threshold - 0.50) < abs(best_threshold - 0.50)
        ):
            best_score = score
            best_threshold = float(threshold)

    best_preds = (prob_array >= best_threshold).astype(int)
    return {
        "threshold": best_threshold,
        "beta": float(beta),
        "oof_fbeta": float(best_score),
        "oof_f1": float(f1_score(y_array, best_preds, zero_division=0)),
        "oof_precision": float(precision_score(y_array, best_preds, zero_division=0)),
        "oof_recall": float(recall_score(y_array, best_preds, zero_division=0)),
    }


def evaluate_classifier(model, X_test, y_test, threshold=0.50):
    """Evaluate a fitted classifier at an explicit probability threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0.0 and 1.0; got {threshold}")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
