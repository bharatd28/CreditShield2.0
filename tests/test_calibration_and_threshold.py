import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ml_engine.src.calibration import select_calibration_strategy
from ml_engine.src.evaluation import find_optimal_threshold
from ml_engine.src.preprocessing import build_preprocessor


class TestCalibrationAndThreshold(unittest.TestCase):
    def test_find_optimal_threshold_selects_higher_recall_when_beta_increases(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        probs = np.array([0.10, 0.20, 0.30, 0.55, 0.25, 0.45, 0.70, 0.90])

        f1_result = find_optimal_threshold(y_true, probs, beta=1.0)
        f2_result = find_optimal_threshold(y_true, probs, beta=2.0)

        self.assertGreaterEqual(f2_result["oof_recall"], f1_result["oof_recall"])
        self.assertLessEqual(f2_result["threshold"], f1_result["threshold"])

    def test_select_calibration_strategy_runs_leak_free_on_training_folds(self):
        rng = np.random.default_rng(42)
        n = 60
        X = pd.DataFrame(
            {
                "SEX": rng.choice([1, 2], size=n),
                "EDUCATION": rng.choice([1, 2, 3], size=n),
                "MARRIAGE": rng.choice([1, 2], size=n),
                "LIMIT_BAL": rng.normal(50000, 15000, size=n),
                "PAY_0": rng.choice([-1, 0, 1, 2], size=n),
            }
        )
        y = pd.Series((X["PAY_0"] >= 1).astype(int))
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X.columns.tolist())),
                ("classifier", LogisticRegression(max_iter=500, class_weight="balanced")),
            ]
        )
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        estimator, oof_probs, summary = select_calibration_strategy(
            pipeline, X, y, cv=cv, method="sigmoid"
        )
        self.assertEqual(len(oof_probs), n)
        self.assertIn(summary["strategy"], {"uncalibrated", "calibrated_sigmoid"})
        estimator.fit(X, y)
        preds = estimator.predict_proba(X)[:, 1]
        self.assertEqual(preds.shape, (n,))
