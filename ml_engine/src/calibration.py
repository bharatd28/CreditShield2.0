"""Leak-free probability calibration selection using training-only cross-validation."""
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import cross_val_predict


def select_calibration_strategy(
    pipeline,
    X_train,
    y_train,
    cv,
    method="sigmoid",
    min_brier_improvement=1e-4,
):
    """Compare uncalibrated vs. calibrated out-of-fold training probabilities.

    Returns (chosen_estimator, oof_probabilities, calibration_summary).
    The test set is never touched here.
    """
    uncal_oof = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    uncal_brier = float(brier_score_loss(y_train, uncal_oof))
    uncal_pr_auc = float(average_precision_score(y_train, uncal_oof))

    calibrated_estimator = CalibratedClassifierCV(
        estimator=clone(pipeline),
        method=method,
        cv=cv,
    )
    cal_oof = cross_val_predict(
        calibrated_estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    cal_brier = float(brier_score_loss(y_train, cal_oof))
    cal_pr_auc = float(average_precision_score(y_train, cal_oof))

    use_calibrated = (uncal_brier - cal_brier) >= min_brier_improvement
    chosen_estimator = calibrated_estimator if use_calibrated else clone(pipeline)
    chosen_oof = cal_oof if use_calibrated else uncal_oof

    summary = {
        "strategy": f"calibrated_{method}" if use_calibrated else "uncalibrated",
        "calibration_method": method if use_calibrated else None,
        "uncalibrated_oof_brier": uncal_brier,
        "calibrated_oof_brier": cal_brier,
        "uncalibrated_oof_pr_auc": uncal_pr_auc,
        "calibrated_oof_pr_auc": cal_pr_auc,
    }
    return chosen_estimator, chosen_oof, summary
