import unittest

import pandas as pd

from ml_engine.src.features import CreditFeatureEngineer, ENGINEERED_COLUMNS


class TestCreditFeatureEngineer(unittest.TestCase):
    def _sample_full_row(self):
        return {
            "LIMIT_BAL": 100000,
            "SEX": 2,
            "EDUCATION": 0,  # Undocumented code -> should map to 4
            "MARRIAGE": 0,   # Undocumented code -> should map to 3
            "AGE": 30,
            "PAY_0": 2,
            "PAY_2": 1,
            "PAY_3": 0,
            "PAY_4": -1,
            "PAY_5": -1,
            "PAY_6": 0,
            "BILL_AMT1": 50000,
            "BILL_AMT2": 40000,
            "BILL_AMT3": 30000,
            "BILL_AMT4": 20000,
            "BILL_AMT5": 10000,
            "BILL_AMT6": 30000,
            "PAY_AMT1": 5000,
            "PAY_AMT2": 5000,
            "PAY_AMT3": 5000,
            "PAY_AMT4": 5000,
            "PAY_AMT5": 5000,
            "PAY_AMT6": 5000,
        }

    def test_adds_expected_domain_features_and_normalizes_codes(self):
        df = pd.DataFrame([self._sample_full_row()])
        engineer = CreditFeatureEngineer()
        transformed = engineer.fit_transform(df)

        self.assertEqual(
            engineer.get_output_columns(df.columns.tolist()),
            transformed.columns.tolist(),
        )
        for col in ENGINEERED_COLUMNS:
            self.assertIn(col, transformed.columns)

        self.assertEqual(int(transformed.loc[0, "EDUCATION"]), 4)
        self.assertEqual(int(transformed.loc[0, "MARRIAGE"]), 3)
        self.assertAlmostEqual(float(transformed.loc[0, "UTILIZATION_1"]), 0.50)
        self.assertAlmostEqual(float(transformed.loc[0, "MEAN_UTILIZATION"]), 0.30)
        self.assertAlmostEqual(float(transformed.loc[0, "UTILIZATION_SPIKE"]), 0.20)
        self.assertAlmostEqual(float(transformed.loc[0, "BILL_TREND"]), 20000.0)
        self.assertGreater(float(transformed.loc[0, "BILL_STD"]), 0.0)
        self.assertEqual(float(transformed.loc[0, "DELAYED_MONTHS"]), 2.0)
        self.assertEqual(float(transformed.loc[0, "SEVERE_DELAY_MONTHS"]), 1.0)
        self.assertEqual(float(transformed.loc[0, "MAX_DELAY"]), 2.0)
        self.assertEqual(float(transformed.loc[0, "RECENT_DELAY_DIFF"]), 2.0)
        self.assertAlmostEqual(float(transformed.loc[0, "WEIGHTED_DELAY"]), 17.0 / 21.0)
        self.assertEqual(float(transformed.loc[0, "IS_RECENTLY_LATE"]), 1.0)
        self.assertAlmostEqual(float(transformed.loc[0, "PAY_TO_BILL_RATIO"]), 30000.0 / 180000.0)
        self.assertAlmostEqual(float(transformed.loc[0, "RECENT_PAY_COVERAGE"]), 5000.0 / 40000.0)
        self.assertAlmostEqual(float(transformed.loc[0, "LAG_PAY_TO_BILL_RATIO"]), 25000.0 / 130000.0)
        self.assertEqual(float(transformed.loc[0, "ZERO_PAY_WITH_BILL_MONTHS"]), 0.0)

    def test_handles_zero_limit_and_zero_bills_safely(self):
        row = self._sample_full_row()
        row["LIMIT_BAL"] = 0
        for i in range(1, 7):
            row[f"BILL_AMT{i}"] = 0
        transformed = CreditFeatureEngineer().transform(pd.DataFrame([row]))
        self.assertFalse(transformed.isna().any().any())
