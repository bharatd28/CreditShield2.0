"""Train, compare, calibrate, threshold-tune, evaluate, and persist CreditShield models."""
import json

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .calibration import select_calibration_strategy
from .config import (
    ARTIFACTS_DIR,
    CALIBRATION_CV_FOLDS,
    CALIBRATION_METHOD,
    CV_FOLDS,
    CV_RESULTS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    THRESHOLD_BETA,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEPS,
    TUNING_CV_FOLDS,
)
from .data_loader import load_dataset
from .evaluation import evaluate_classifier, find_optimal_threshold
from .models import build_candidate_models, tune_candidate


def main():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = build_candidate_models(X.columns.tolist())
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = []

    print(f"Dataset loaded: {len(X):,} rows, {X.shape[1]} features")
    print(f"Training rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print("\nComparing candidate models using training-only cross-validation...\n")

    for name, pipeline in candidates.items():
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        mean_score = float(scores.mean())
        std_score = float(scores.std())
        results.append({"model": name, "cv_pr_auc_mean": mean_score, "cv_pr_auc_std": std_score})
        print(f"{name}: PR-AUC {mean_score:.4f} (+/- {std_score:.4f})")

    results_df = pd.DataFrame(results).sort_values("cv_pr_auc_mean", ascending=False)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(CV_RESULTS_PATH, index=False)

    # Select model, tune on training CV, calibrate, and tune threshold strictly on training CV.
    best_name = results_df.iloc[0]["model"]
    best_cv_score = float(results_df.iloc[0]["cv_pr_auc_mean"])
    tuning_cv = StratifiedKFold(
        n_splits=TUNING_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    calibration_cv = StratifiedKFold(
        n_splits=CALIBRATION_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    print(f"\nTuning top candidate '{best_name}' on {TUNING_CV_FOLDS}-fold training CV...")
    best_pipeline, tuning_summary = tune_candidate(
        best_name,
        candidates[best_name],
        best_cv_score,
        X_train,
        y_train,
        cv=tuning_cv,
    )
    print(f"Selecting calibration strategy on {CALIBRATION_CV_FOLDS}-fold training CV...")
    final_estimator, oof_probabilities, calibration_summary = select_calibration_strategy(
        best_pipeline,
        X_train,
        y_train,
        cv=calibration_cv,
        method=CALIBRATION_METHOD,
    )
    print("Tuning decision threshold on out-of-fold training probabilities...")
    threshold_summary = find_optimal_threshold(
        y_train,
        oof_probabilities,
        beta=THRESHOLD_BETA,
        min_threshold=THRESHOLD_MIN,
        max_threshold=THRESHOLD_MAX,
        num_steps=THRESHOLD_STEPS,
    )
    decision_threshold = threshold_summary["threshold"]

    # Fit once on full training set, then evaluate once on the held-out test set.
    final_estimator.fit(X_train, y_train)
    test_metrics = evaluate_classifier(
        final_estimator,
        X_test,
        y_test,
        threshold=decision_threshold,
    )

    bundle = {
        "model": final_estimator,
        "model_name": best_name,
        "feature_columns": X.columns.tolist(),
        "target_column": TARGET_COLUMN,
        "decision_threshold": decision_threshold,
        "calibration_strategy": calibration_summary["strategy"],
        "selection_metric": "mean cross-validated PR-AUC on training data",
    }
    joblib.dump(bundle, MODEL_PATH)

    report = {
        "selected_model": best_name,
        "selection_metric": bundle["selection_metric"],
        "tuning_summary": tuning_summary,
        "calibration_summary": calibration_summary,
        "threshold_tuning": threshold_summary,
        "cross_validation_results": results,
        "test_metrics": test_metrics,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "note": "Model selection, calibration, and threshold tuning used training CV only; X_test was evaluated once.",
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCross-validation comparison:")
    print(results_df.to_string(index=False))
    print(f"\nSelected model: {best_name} ({calibration_summary['strategy']})")
    if tuning_summary["tuned"]:
        print(
            f"Hyperparameter tuning improved CV PR-AUC: "
            f"{tuning_summary['baseline_cv_pr_auc']:.4f} -> {tuning_summary['tuned_cv_pr_auc']:.4f}"
        )
    print(
        f"OOF Brier score -> uncalibrated: {calibration_summary['uncalibrated_oof_brier']:.4f} | "
        f"calibrated ({CALIBRATION_METHOD}): {calibration_summary['calibrated_oof_brier']:.4f}"
    )
    print(
        f"Tuned decision threshold (OOF F{THRESHOLD_BETA:g}): {decision_threshold:.4f} "
        f"(OOF precision={threshold_summary['oof_precision']:.4f}, "
        f"recall={threshold_summary['oof_recall']:.4f})"
    )
    print("Final held-out test metrics:")
    for metric in ["threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score"]:
        print(f"  {metric}: {test_metrics[metric]:.4f}")
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved CV results: {CV_RESULTS_PATH}")


if __name__ == "__main__":
    main()
