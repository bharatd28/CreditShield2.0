"""Load and validate the original credit-default dataset."""
import pandas as pd

from .config import DATA_PATH, ID_COLUMN, TARGET_COLUMN


def load_dataset(path=DATA_PATH):
    """Load the CSV and perform basic structural/data-quality checks."""
    path = str(path)
    df = pd.read_csv(path)

    required = {ID_COLUMN, TARGET_COLUMN}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Dataset contains no records.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")

    target_values = set(df[TARGET_COLUMN].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Target must contain only 0 and 1; found {sorted(target_values)}")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("The ID column contains duplicate customer IDs.")

    # The ID is an identifier, not a predictive feature.
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN]).copy()
    y = df[TARGET_COLUMN].astype("int64").copy()

    if X.isna().any().any():
        raise ValueError("Feature columns contain missing values. Define an imputation strategy before training.")

    return X, y
