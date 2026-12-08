# CreditShield 2.0

A modular, leak-free credit default risk prediction system built on the UCI Default of Credit Card Clients dataset (30,000 records, 23 raw features).

> **Project Status:** Phase 1 (ML Engineering) is complete and verified. Planned next phases: Phase 2 (FastAPI + PostgreSQL backend) and Phase 3 (React + TypeScript dashboard).

## Project Layout

```text
ml_engine/
├── data/raw/default_of_credit_card_clients.csv
├── artifacts/
│   ├── cross_validation_results.csv
│   └── evaluation_metrics.json
└── src/
    ├── config.py          # Central paths, split/CV constants, calibration & threshold config
    ├── data_loader.py     # Dataset loading and schema/integrity validation
    ├── features.py        # Stateless row-wise CreditFeatureEngineer (15 domain features)
    ├── preprocessing.py   # ColumnTransformer (OneHotEncoder + StandardScaler)
    ├── models.py          # 7 candidate Pipelines + training-only RandomizedSearchCV tuning
    ├── calibration.py     # Leak-free OOF Brier comparison (uncalibrated vs. sigmoid)
    ├── evaluation.py      # OOF F-beta threshold tuning + held-out evaluation metrics
    ├── train.py           # Offline training, calibration, thresholding, and persistence
    └── predict.py         # Online inference validation and thresholded predictions
tests/
├── test_data_loader.py
├── test_features.py
├── test_preprocessing_and_models.py
├── test_calibration_and_threshold.py
└── test_evaluation_and_predict.py
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Unit Tests

```powershell
python -m unittest discover -s tests -v
```

## Train & Evaluate Models

```powershell
python -m ml_engine.src.train
```

Note: `ml_engine/artifacts/*.joblib` is excluded from Git to keep the repository lightweight. Running `train` generates `ml_engine/artifacts/best_model.joblib` locally alongside `evaluation_metrics.json` and `cross_validation_results.csv`.

### Pipeline Workflow & Leakage Prevention

1. **Validation & Identifier Exclusion:** `data_loader.py` verifies schema/target integrity and removes `ID`.
2. **Stratified Hold-Out:** Splits 80% training (`24,000` rows) / 20% test (`6,000` rows). `X_test` is untouched until final evaluation.
3. **In-Pipeline Transformations:** Every candidate wraps `CreditFeatureEngineer` + `ColumnTransformer` inside a `sklearn.pipeline.Pipeline`, fitting scaling/encoding independently inside each CV training fold.
4. **Model Selection & Tuning:** Compares 7 candidates via 5-fold stratified CV scored on **PR-AUC** (`average_precision`), then tunes the top candidate strictly on training CV.
5. **Calibration & Threshold Tuning:** `calibration.py` compares uncalibrated vs. sigmoid-calibrated out-of-fold (OOF) Brier score on `X_train`, and `evaluation.py` selects the $F_1$-optimal decision threshold on OOF training probabilities.

### Latest Verified Results (`X_test`, 6,000 rows)

From `ml_engine/artifacts/evaluation_metrics.json`:

* **Selected Model:** `Soft Voting Ensemble` (`HistGradientBoosting` + `Random Forest` + `Logistic Regression`) with `calibrated_sigmoid`
* **Tuned Threshold:** `0.2800` (selected on training OOF $F_1$)
* **PR-AUC:** `0.5623`
* **ROC-AUC:** `0.7827`
* **Recall (Default = 1):** `0.5825`
* **Precision (Default = 1):** `0.5230`
* **F1 Score:** `0.5512`
* **Accuracy:** `0.7902`
* **Brier Score:** `0.1348` (OOF uncalibrated `0.1714` → OOF calibrated `0.1331`)

## Inference Usage

After training (`best_model.joblib` present):

```python
import pandas as pd
from ml_engine.src.predict import predict_customers

customer = pd.DataFrame([{
    # All 23 raw UCI feature columns (no ID or target column)
}])

result = predict_customers(customer)
print(result)
```

`predict.py` validates column names, rejects missing/non-numeric/non-finite inputs without echoing raw customer values in error messages, reorders features to match training, and applies the saved `decision_threshold`.
