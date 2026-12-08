import unittest

import numpy as np
import pandas as pd

from ml_engine.src.evaluation import evaluate_classifier
from ml_engine.src.predict import predict_customers, validate_and_order_features


class _DummyProbabilityModel:
    """Minimal classifier stub returning deterministic probabilities from feature 'score'."""

    def predict_proba(self, X):
        probs = np.clip(X["score"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - probs, probs])


class TestEvaluationAndPredict(unittest.TestCase):
    def test_evaluate_classifier_applies_custom_threshold(self):
        model = _DummyProbabilityModel()
        X_test = pd.DataFrame({"score": [0.20, 0.40, 0.60, 0.80]})
        y_test = pd.Series([0, 1, 1, 1])

        metrics_default = evaluate_classifier(model, X_test, y_test, threshold=0.50)
        metrics_low = evaluate_classifier(model, X_test, y_test, threshold=0.35)

        self.assertEqual(metrics_default["confusion_matrix"], [[1, 0], [1, 2]])
        self.assertEqual(metrics_low["confusion_matrix"], [[1, 0], [0, 3]])
        self.assertEqual(metrics_low["recall"], 1.0)
        self.assertIn("brier_score", metrics_low)

    def test_predict_customers_honors_threshold_and_reorders_columns(self):
        bundle = {
            "model": _DummyProbabilityModel(),
            "model_name": "DummyModel",
            "feature_columns": ["score", "AGE"],
            "decision_threshold": 0.35,
        }
        # Supply keys in reverse column order.
        result = predict_customers({"AGE": 32, "score": 0.40}, bundle=bundle)
        self.assertEqual(int(result.loc[0, "prediction"]), 1)
        self.assertAlmostEqual(float(result.loc[0, "default_probability"]), 0.40)
        self.assertAlmostEqual(float(result.loc[0, "decision_threshold"]), 0.35)
        self.assertEqual(result.loc[0, "model"], "DummyModel")

    def test_validate_and_order_features_rejects_bad_inputs_safely(self):
        expected = ["LIMIT_BAL", "AGE"]

        with self.assertRaises(ValueError):
            validate_and_order_features({"LIMIT_BAL": 10000}, expected)

        with self.assertRaises(ValueError):
            validate_and_order_features({"LIMIT_BAL": 10000, "AGE": None}, expected)

        with self.assertRaises(ValueError):
            validate_and_order_features({"LIMIT_BAL": np.inf, "AGE": 30}, expected)

        # Ensure sensitive raw string values are not echoed in validation errors.
        with self.assertRaises(ValueError) as ctx:
            validate_and_order_features({"LIMIT_BAL": "SECRET_RAW_VALUE", "AGE": 30}, expected)
        self.assertNotIn("SECRET_RAW_VALUE", str(ctx.exception))
