"""Central configuration and project paths."""
from pathlib import Path

# Resolve paths from this file, not from the terminal's current directory.
ML_ENGINE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ML_ENGINE_DIR.parent
DATA_PATH = ML_ENGINE_DIR / "data" / "raw" / "default_of_credit_card_clients.csv"
ARTIFACTS_DIR = ML_ENGINE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
CV_RESULTS_PATH = ARTIFACTS_DIR / "cross_validation_results.csv"

TARGET_COLUMN = "default payment next month"
ID_COLUMN = "ID"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TUNING_CV_FOLDS = 3
TUNING_N_ITER = 12
ENSEMBLE_TUNING_N_ITER = 6
CALIBRATION_CV_FOLDS = 3

# Calibration and threshold-tuning settings (applied strictly on training folds).
CALIBRATION_METHOD = "sigmoid"
THRESHOLD_BETA = 1.0
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEPS = 181

# These are categorical codes in the source dataset. The remaining features
# are treated as numeric inputs by the baseline preprocessing pipeline.
CATEGORICAL_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE"]
