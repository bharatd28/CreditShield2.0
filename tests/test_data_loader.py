import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml_engine.src.config import ID_COLUMN, TARGET_COLUMN
from ml_engine.src.data_loader import load_dataset


class TestDataLoader(unittest.TestCase):
    def test_dataset_shape_and_target_values(self):
        X, y = load_dataset()
        self.assertEqual(X.shape, (30000, 23))
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertNotIn(ID_COLUMN, X.columns)
        self.assertNotIn(TARGET_COLUMN, X.columns)

    def test_rejects_duplicate_ids(self):
        df = pd.DataFrame(
            {
                ID_COLUMN: [1, 1],
                TARGET_COLUMN: [0, 1],
                "LIMIT_BAL": [20000, 30000],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "dup.csv"
            df.to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_dataset(csv_path)

    def test_rejects_invalid_target_values(self):
        df = pd.DataFrame(
            {
                ID_COLUMN: [1, 2],
                TARGET_COLUMN: [0, 2],
                "LIMIT_BAL": [20000, 30000],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad_target.csv"
            df.to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "0 and 1"):
                load_dataset(csv_path)
