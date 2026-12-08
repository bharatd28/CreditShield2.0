"""Load the saved model bundle and predict for new customer records."""
import joblib
import numpy as np
import pandas as pd

from .config import MODEL_PATH


def load_model_bundle(path=MODEL_PATH):
    """Load a persisted model bundle from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Train the models first with: "
            "python -m ml_engine.src.train"
        )
    return joblib.load(path)


def validate_and_order_features(customer_data, expected_columns):
    """Validate inference inputs and return a numeric DataFrame in training column order."""
    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])
    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("customer_data must be a pandas DataFrame or dictionary.")
    if customer_data.empty:
        raise ValueError("customer_data must contain at least one record.")

    missing = sorted(set(expected_columns) - set(customer_data.columns))
    extra = sorted(set(customer_data.columns) - set(expected_columns))
    if missing or extra:
        raise ValueError(f"Feature mismatch. Missing: {missing}; unexpected: {extra}")

    ordered_data = customer_data.loc[:, expected_columns].copy()
    for column in expected_columns:
        try:
            ordered_data[column] = pd.to_numeric(ordered_data[column], errors="raise")
        except (TypeError, ValueError) as exc:
            # Report only the column name so raw customer values are never exposed in logs/errors.
            raise ValueError(f"Feature '{column}' must contain numeric values.") from exc

    if ordered_data.isna().any().any():
        null_columns = sorted(ordered_data.columns[ordered_data.isna().any()].tolist())
        raise ValueError(f"Input contains missing values in columns: {null_columns}")

    if not np.isfinite(ordered_data.to_numpy(dtype=float)).all():
        raise ValueError("Input contains non-finite (inf or -inf) values.")

    return ordered_data


def predict_customers(customer_data, bundle=None):
    """Return thresholded class predictions and class-1 probabilities."""
    bundle = bundle or load_model_bundle()
    ordered_data = validate_and_order_features(customer_data, bundle["feature_columns"])

    model = bundle["model"]
    threshold = float(bundle.get("decision_threshold", 0.50))
    probabilities = model.predict_proba(ordered_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame(
        {
            "prediction": predictions,
            "default_probability": probabilities,
            "decision_threshold": threshold,
            "model": bundle["model_name"],
        }
    )
