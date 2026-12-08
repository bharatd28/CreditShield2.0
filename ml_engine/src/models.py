"""Candidate classification models, sklearn pipelines, and training-only tuning."""
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import ENSEMBLE_TUNING_N_ITER, RANDOM_STATE, TUNING_N_ITER
from .features import CreditFeatureEngineer
from .preprocessing import build_preprocessor


def _build_logistic_regression():
    return LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
    )


def _build_random_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _build_hist_gb():
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def build_candidate_models(feature_columns):
    """Return a pipeline for each candidate algorithm.

    Feature engineering and preprocessing live inside each pipeline so all
    transformations run identically at training and inference without leakage.
    """
    estimators = {
        "Logistic Regression": _build_logistic_regression(),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced", random_state=RANDOM_STATE, max_iter=3000
            ),
            cv=3,
            method="sigmoid",
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, min_samples_leaf=5
        ),
        "Random Forest": _build_random_forest(),
        "HistGradientBoosting": _build_hist_gb(),
        "Soft Voting Ensemble": VotingClassifier(
            estimators=[
                ("hgb", _build_hist_gb()),
                ("rf", _build_random_forest()),
                ("lr", _build_logistic_regression()),
            ],
            voting="soft",
            weights=[2, 2, 1],
        ),
        "K-Nearest Neighbours": KNeighborsClassifier(
            n_neighbors=7, weights="distance", n_jobs=-1
        ),
    }

    pipelines = {}
    for name, estimator in estimators.items():
        feature_engineer = CreditFeatureEngineer()
        engineered_columns = feature_engineer.get_output_columns(feature_columns)
        pipelines[name] = Pipeline(
            steps=[
                ("features", feature_engineer),
                ("preprocessor", build_preprocessor(engineered_columns)),
                ("classifier", estimator),
            ]
        )
    return pipelines


def get_tuning_space(model_name):
    """Return hyperparameter search space for supported top candidates."""
    spaces = {
        "HistGradientBoosting": {
            "classifier__max_iter": [200, 300, 400],
            "classifier__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "classifier__max_leaf_nodes": [15, 31, 45, 63],
            "classifier__min_samples_leaf": [20, 30, 50, 80],
            "classifier__l2_regularization": [0.1, 1.0, 5.0, 10.0],
        },
        "Random Forest": {
            "classifier__n_estimators": [200, 300],
            "classifier__max_depth": [10, 12, 16],
            "classifier__min_samples_leaf": [5, 10, 20],
            "classifier__max_features": ["sqrt", 0.4, 0.6],
        },
        "Soft Voting Ensemble": {
            "classifier__weights": [[3, 2, 1], [2, 2, 1], [3, 1, 1], [2, 1, 1]],
            "classifier__hgb__learning_rate": [0.03, 0.05, 0.08],
            "classifier__hgb__max_leaf_nodes": [15, 31, 45],
            "classifier__hgb__min_samples_leaf": [20, 40, 60],
            "classifier__hgb__l2_regularization": [0.5, 1.0, 5.0],
            "classifier__rf__max_depth": [10, 12],
        },
        "Logistic Regression": {
            "classifier__C": [0.05, 0.1, 1.0, 5.0],
        },
    }
    return spaces.get(model_name)


def tune_candidate(
    model_name,
    pipeline,
    baseline_cv_score,
    X_train,
    y_train,
    cv,
    n_iter=None,
):
    """Tune a winning pipeline on X_train CV only; keep baseline if tuning does not improve."""
    param_space = get_tuning_space(model_name)
    if not param_space:
        return clone(pipeline), {
            "tuned": False,
            "baseline_cv_pr_auc": float(baseline_cv_score),
            "tuned_cv_pr_auc": float(baseline_cv_score),
            "best_params": {},
        }

    if n_iter is None:
        n_iter = (
            ENSEMBLE_TUNING_N_ITER
            if model_name == "Soft Voting Ensemble"
            else TUNING_N_ITER
        )

    search = RandomizedSearchCV(
        estimator=clone(pipeline),
        param_distributions=param_space,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
    )
    search.fit(X_train, y_train)

    tuned_score = float(search.best_score_)
    if tuned_score > baseline_cv_score:
        best_pipeline = clone(pipeline).set_params(**search.best_params_)
        return best_pipeline, {
            "tuned": True,
            "baseline_cv_pr_auc": float(baseline_cv_score),
            "tuned_cv_pr_auc": tuned_score,
            "best_params": search.best_params_,
        }

    return clone(pipeline), {
        "tuned": False,
        "baseline_cv_pr_auc": float(baseline_cv_score),
        "tuned_cv_pr_auc": tuned_score,
        "best_params": {},
    }
