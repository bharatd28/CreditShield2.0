import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ml_engine.src.models import build_candidate_models, tune_candidate
from ml_engine.src.preprocessing import build_preprocessor


class TestPreprocessingAndModels(unittest.TestCase):
    def setUp(self):
        self.train_df = pd.DataFrame(
            {
                "SEX": [1, 2, 1, 2],
                "EDUCATION": [1, 2, 3, 2],
                "MARRIAGE": [1, 2, 1, 2],
                "LIMIT_BAL": [10000, 20000, 30000, 40000],
                "AGE": [25, 35, 45, 55],
            }
        )
        self.y_train = pd.Series([0, 1, 0, 1])

    def test_preprocessor_scales_training_only_and_handles_unknown_category(self):
        preprocessor = build_preprocessor(self.train_df.columns.tolist())
        transformed_train = preprocessor.fit_transform(self.train_df)
        self.assertIsInstance(transformed_train, np.ndarray)

        # Last two columns correspond to numeric features LIMIT_BAL and AGE.
        numeric_part = transformed_train[:, -2:]
        self.assertTrue(np.allclose(numeric_part.mean(axis=0), 0.0, atol=1e-7))

        # Unseen category codes at inference should not crash due to handle_unknown="ignore".
        unseen_df = pd.DataFrame(
            {
                "SEX": [99],
                "EDUCATION": [99],
                "MARRIAGE": [99],
                "LIMIT_BAL": [50000],
                "AGE": [60],
            }
        )
        transformed_unseen = preprocessor.transform(unseen_df)
        self.assertEqual(transformed_unseen.shape[1], transformed_train.shape[1])

    def test_candidate_models_all_contain_preprocessor_and_classifier(self):
        pipelines = build_candidate_models(self.train_df.columns.tolist())
        expected_names = {
            "Logistic Regression",
            "Support Vector Machine",
            "Decision Tree",
            "Random Forest",
            "HistGradientBoosting",
            "Soft Voting Ensemble",
            "K-Nearest Neighbours",
        }
        self.assertEqual(set(pipelines.keys()), expected_names)
        for pipeline in pipelines.values():
            self.assertEqual(
                list(pipeline.named_steps.keys()),
                ["features", "preprocessor", "classifier"],
            )

    def test_tune_candidate_keeps_baseline_when_search_does_not_beat_it(self):
        rng = np.random.default_rng(7)
        n = 40
        X = pd.DataFrame(
            {
                "SEX": rng.choice([1, 2], size=n),
                "EDUCATION": rng.choice([1, 2, 3], size=n),
                "MARRIAGE": rng.choice([1, 2], size=n),
                "LIMIT_BAL": rng.normal(50000, 10000, size=n),
                "AGE": rng.integers(22, 60, size=n),
            }
        )
        y = pd.Series(rng.choice([0, 1], size=n))
        pipeline = build_candidate_models(X.columns.tolist())["Logistic Regression"]
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

        chosen, summary = tune_candidate(
            "Logistic Regression",
            pipeline,
            baseline_cv_score=1.0,  # Impossible to beat, must preserve baseline.
            X_train=X,
            y_train=y,
            cv=cv,
            n_iter=2,
        )
        self.assertFalse(summary["tuned"])
        self.assertEqual(chosen.get_params()["classifier__C"], 1.0)
