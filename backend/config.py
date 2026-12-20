
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

FEATURE_PATH = (
    BASE_DIR
    / "data/integrated/historical/features"
    / "chamoli_historical_advanced_features.csv"
)

SUSCEPTIBILITY_PATH = (
    BASE_DIR
    / "data/processed/susceptibility"
    / "chamoli_static_susceptibility.csv"
)

BOUNDARY_PATH = (
    BASE_DIR
    / "data/processed/boundaries"
    / "chamoli_villages_utm44.gpkg"
)

EVALUATION_DIR = (
    BASE_DIR / "outputs/ml/evaluation"
)

MODEL_COMPARISON_PATH = (
    BASE_DIR
    / "outputs/ml/comparison"
    / "model_comparison.csv"
)

AVAILABLE_MODELS = {

    "logistic_regression":
        MODEL_DIR / "logistic_regression.joblib",

    "random_forest":
        MODEL_DIR / "random_forest.joblib",

    "xgboost":
        MODEL_DIR / "xgboost.joblib"

}

DEFAULT_MODEL = "logistic_regression"

DISTRICT = "Chamoli"

STATE = "Uttarakhand"

COUNTRY = "India"

API_VERSION = "1.0.0"

HAZARD_COLORS = {

    "Very Low": "#15803d",

    "Low": "#84cc16",

    "Moderate": "#eab308",

    "High": "#f97316",

    "Very High": "#dc2626",

    "Unknown": "#9ca3af"

}
