"""Domain-specific, row-wise feature engineering inside the sklearn Pipeline."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
PAY_STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

ENGINEERED_COLUMNS = [
    "UTILIZATION_1",
    "MEAN_UTILIZATION",
    "UTILIZATION_SPIKE",
    "BILL_TREND",
    "BILL_STD",
    "PAY_TO_BILL_RATIO",
    "RECENT_PAY_COVERAGE",
    "LAG_PAY_TO_BILL_RATIO",
    "ZERO_PAY_WITH_BILL_MONTHS",
    "DELAYED_MONTHS",
    "SEVERE_DELAY_MONTHS",
    "MAX_DELAY",
    "RECENT_DELAY_DIFF",
    "WEIGHTED_DELAY",
    "IS_RECENTLY_LATE",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leak-free row-wise credit risk features and normalize rare codes."""

    def fit(self, X, y=None):
        """Stateless transformer; no parameters are learned across rows."""
        return self

    def get_output_columns(self, input_columns):
        """Return deterministic output column names for a given input schema."""
        cols = list(input_columns)
        col_set = set(cols)

        if "LIMIT_BAL" in col_set and set(BILL_COLUMNS).issubset(col_set):
            cols.extend(["UTILIZATION_1", "MEAN_UTILIZATION", "UTILIZATION_SPIKE"])
        if set(BILL_COLUMNS).issubset(col_set):
            cols.extend(["BILL_TREND", "BILL_STD"])
        if set(BILL_COLUMNS).issubset(col_set) and set(PAY_AMT_COLUMNS).issubset(col_set):
            cols.extend(
                [
                    "PAY_TO_BILL_RATIO",
                    "RECENT_PAY_COVERAGE",
                    "LAG_PAY_TO_BILL_RATIO",
                    "ZERO_PAY_WITH_BILL_MONTHS",
                ]
            )
        if set(PAY_STATUS_COLUMNS).issubset(col_set):
            cols.extend(
                [
                    "DELAYED_MONTHS",
                    "SEVERE_DELAY_MONTHS",
                    "MAX_DELAY",
                    "RECENT_DELAY_DIFF",
                    "WEIGHTED_DELAY",
                    "IS_RECENTLY_LATE",
                ]
            )
        return cols

    def transform(self, X):
        """Return a copy of X with normalized category codes and engineered features."""
        df = X.copy()

        # Group undocumented UCI category codes into their respective 'other' bucket.
        if "EDUCATION" in df.columns:
            df["EDUCATION"] = df["EDUCATION"].where(~df["EDUCATION"].isin([0, 5, 6]), 4)
        if "MARRIAGE" in df.columns:
            df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"] != 0, 3)

        col_set = set(df.columns)
        if "LIMIT_BAL" in col_set and set(BILL_COLUMNS).issubset(col_set):
            safe_limit = np.maximum(df["LIMIT_BAL"].to_numpy(dtype=float), 1.0)
            bills = df[BILL_COLUMNS].to_numpy(dtype=float)
            util_1 = df["BILL_AMT1"].to_numpy(dtype=float) / safe_limit
            mean_util = bills.mean(axis=1) / safe_limit
            df["UTILIZATION_1"] = util_1
            df["MEAN_UTILIZATION"] = mean_util
            df["UTILIZATION_SPIKE"] = util_1 - mean_util

        if set(BILL_COLUMNS).issubset(col_set):
            bills = df[BILL_COLUMNS].to_numpy(dtype=float)
            df["BILL_TREND"] = (
                df["BILL_AMT1"].to_numpy(dtype=float) - df["BILL_AMT6"].to_numpy(dtype=float)
            )
            df["BILL_STD"] = bills.std(axis=1)

        if set(BILL_COLUMNS).issubset(col_set) and set(PAY_AMT_COLUMNS).issubset(col_set):
            bills = df[BILL_COLUMNS].to_numpy(dtype=float)
            payments = np.maximum(df[PAY_AMT_COLUMNS].to_numpy(dtype=float), 0.0)
            positive_bills = np.maximum(bills, 0.0).sum(axis=1)
            df["PAY_TO_BILL_RATIO"] = payments.sum(axis=1) / np.maximum(positive_bills, 1.0)

            # In the UCI dataset, PAY_AMT_i pays down BILL_AMT_{i+1} from the prior month.
            bill_2 = df["BILL_AMT2"].to_numpy(dtype=float)
            pay_1 = np.maximum(df["PAY_AMT1"].to_numpy(dtype=float), 0.0)
            df["RECENT_PAY_COVERAGE"] = np.where(
                bill_2 > 0.0,
                np.clip(pay_1 / np.maximum(bill_2, 1.0), 0.0, 5.0),
                1.0,
            )

            lagged_bills = np.maximum(bills[:, 1:6], 0.0)
            lagged_payments = payments[:, 0:5]
            df["LAG_PAY_TO_BILL_RATIO"] = np.clip(
                lagged_payments.sum(axis=1) / np.maximum(lagged_bills.sum(axis=1), 1.0),
                0.0,
                5.0,
            )
            df["ZERO_PAY_WITH_BILL_MONTHS"] = (
                (bills[:, 1:6] > 0.0) & (lagged_payments <= 0.0)
            ).sum(axis=1).astype(float)

        if set(PAY_STATUS_COLUMNS).issubset(col_set):
            pay_statuses = df[PAY_STATUS_COLUMNS].to_numpy(dtype=float)
            non_negative_delays = np.maximum(pay_statuses, 0.0)
            recency_weights = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

            df["DELAYED_MONTHS"] = (pay_statuses > 0).sum(axis=1).astype(float)
            df["SEVERE_DELAY_MONTHS"] = (pay_statuses >= 2).sum(axis=1).astype(float)
            df["MAX_DELAY"] = pay_statuses.max(axis=1)
            df["RECENT_DELAY_DIFF"] = (
                df["PAY_0"].to_numpy(dtype=float) - df["PAY_6"].to_numpy(dtype=float)
            )
            df["WEIGHTED_DELAY"] = (non_negative_delays @ recency_weights) / recency_weights.sum()
            df["IS_RECENTLY_LATE"] = (df["PAY_0"].to_numpy(dtype=float) >= 1).astype(float)

        return df
