
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "logistic_regression"

# Available alternatives:
# MODEL_NAME = "random_forest"
# MODEL_NAME = "xgboost"

MODEL_PATH = (
    BASE_DIR / "models" / f"{MODEL_NAME}.joblib"
)

FEATURE_PATH = (
    BASE_DIR
    / "data/integrated/historical/features"
    / "chamoli_historical_advanced_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "data/processed/ml_hazard"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. LOAD TRAINED MODEL
# ==========================================================

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]

FEATURES = artifact["features"]

THRESHOLD = artifact["threshold"]

config = artifact["training_configuration"]

MIN_COMPLETENESS = config.get(
    "minimum_completeness", 0.60
)

print("Loaded model:", artifact["model_name"])

print("Number of predictors:", len(FEATURES))

print("Decision threshold:", THRESHOLD)


# ==========================================================
# 3. LOAD HISTORICAL FEATURES
# ==========================================================

df = pd.read_csv(FEATURE_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate historical dates.")

missing_columns = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing predictors: {missing_columns}"
    )

X = df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

print("Historical dataset:", X.shape)


# ==========================================================
# 4. DATA QUALITY CHECK
# ==========================================================

df["ml_feature_completeness"] = (
    X.notna().mean(axis=1)
)

valid = (

    df["ml_feature_completeness"]
    .ge(MIN_COMPLETENESS)

    & X["forecast_rainfall_daily_mm"].notna()

)

print("Valid observations:", valid.sum())

print("Invalid observations:", (~valid).sum())

if not valid.any():
    raise ValueError("No usable observations.")


# ==========================================================
# 5. GENERATE ML HAZARD SCORES
# ==========================================================

df["ml_hazard_score"] = np.nan

df.loc[valid, "ml_hazard_score"] = (
    model.predict_proba(
        X.loc[valid]
    )[:, 1]
)

df["ml_predicted_label"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="Int64"
)

df.loc[valid, "ml_predicted_label"] = (

    df.loc[valid, "ml_hazard_score"]
    .ge(THRESHOLD)
    .astype(int)

)


# ==========================================================
# 6. HAZARD LEVEL CLASSIFICATION
# ==========================================================

def classify_hazard(score):

    if pd.isna(score):
        return "Unknown"

    if score < 0.20:
        return "Very Low"

    elif score < 0.40:
        return "Low"

    elif score < 0.60:
        return "Moderate"

    elif score < 0.80:
        return "High"

    return "Very High"


df["ml_hazard_level"] = (
    df["ml_hazard_score"]
    .apply(classify_hazard)
)

df["model_name"] = artifact["model_name"]

df["prediction_status"] = np.where(

    valid,

    "Available",

    "Insufficient Data"

)


# ==========================================================
# 7. IDENTIFY TRAINING AND TEST PERIODS
# ==========================================================

train_end = pd.Timestamp(
    config["train_end_date"]
)

test_start = pd.Timestamp(
    config["test_start_date"]
)

df["prediction_period"] = np.select(

    [
        df["date"].le(train_end),
        df["date"].ge(test_start)
    ],

    [
        "Training Period",
        "Test Period"
    ],

    default="Temporal Gap"

)


# ==========================================================
# 8. EXPORT DAILY HAZARD DATA
# ==========================================================

columns = [

    "date",

    "district",

    "observation_cutoff_date",

    "flood_label",

    "provisional_label",

    "label_status",

    "episode_id",

    "ml_feature_completeness",

    "ml_hazard_score",

    "ml_predicted_label",

    "ml_hazard_level",

    "prediction_status",

    "prediction_period",

    "model_name"

]

result = df[columns + FEATURES].copy()

result.to_csv(

    OUTPUT_DIR / "chamoli_ml_daily_hazard.csv",

    index=False

)


# ==========================================================
# 9. EXPORT FLOOD EVENT AUDIT
# ==========================================================

flood_events = result.loc[
    result["provisional_label"].eq(1)
]

flood_events.to_csv(

    OUTPUT_DIR / "ml_flood_event_audit.csv",

    index=False

)

print("\nHistorical flood event scores:")

print(

    flood_events[[

        "date",

        "ml_hazard_score",

        "ml_hazard_level",

        "ml_predicted_label",

        "prediction_period"

    ]].to_string(index=False)

)


# ==========================================================
# 10. EXPORT LATEST AVAILABLE HISTORICAL SCORE
# ==========================================================

latest = result.loc[
    result["ml_hazard_score"].notna()
].tail(1)

latest.to_csv(

    OUTPUT_DIR / "latest_ml_hazard.csv",

    index=False

)


# ==========================================================
# 11. SUMMARY
# ==========================================================

summary = (

    result["ml_hazard_level"]

    .value_counts()

    .rename_axis("hazard_level")

    .reset_index(name="number_of_days")

)

summary.to_csv(

    OUTPUT_DIR / "ml_hazard_summary.csv",

    index=False

)

print("\nHazard distribution:")

print(summary.to_string(index=False))

print("\nLatest available historical prediction:")

print(latest[[
    "date",
    "ml_hazard_score",
    "ml_hazard_level"
]].to_string(index=False))

print("\nML hazard estimation completed.")

print("Output directory:", OUTPUT_DIR)
