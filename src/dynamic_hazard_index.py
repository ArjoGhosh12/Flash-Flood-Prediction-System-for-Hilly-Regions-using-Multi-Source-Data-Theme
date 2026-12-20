
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data/integrated/chamoli_advanced_features.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed/hazard"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Provisional reference values.
# These are scaling constants, not validated
# flash flood warning thresholds.

FEATURE_CONFIG = {
    "forecast_rainfall_daily_mm": {
        "weight": 0.30,
        "reference": 100.0
    },
    "forecast_rainfall_sum_3d": {
        "weight": 0.25,
        "reference": 200.0
    },
    "forecast_rainfall_sum_7d": {
        "weight": 0.15,
        "reference": 350.0
    },
    "forecast_soil_moisture_daily": {
        "weight": 0.20,
        "reference": 0.50
    },
    "forecast_antecedent_precipitation_index": {
        "weight": 0.10,
        "reference": 150.0
    }
}


# ==========================================================
# 2. LOAD ENVIRONMENTAL FEATURES
# ==========================================================

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

df = df.sort_values("date").reset_index(drop=True)

if df.empty or df["date"].duplicated().any():
    raise ValueError("Invalid daily dataset.")

missing_columns = (
    set(FEATURE_CONFIG) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing features: {missing_columns}"
    )

print("Daily observations:", len(df))


# ==========================================================
# 3. NORMALIZE ENVIRONMENTAL FEATURES
# ==========================================================

normalized_columns = []

for feature, config in FEATURE_CONFIG.items():

    values = pd.to_numeric(
        df[feature],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    values = values.where(values >= 0)

    if feature == "forecast_soil_moisture_daily":
        values = values.where(values <= 1)

    column = f"normalized_{feature}"

    df[column] = (
        values / config["reference"]
    ).clip(0, 1)

    normalized_columns.append(column)

    print(f"Normalized: {feature}")


# ==========================================================
# 4. CALCULATE DYNAMIC HAZARD
# ==========================================================

df["dynamic_hazard_index"] = 0.0

for feature, config in FEATURE_CONFIG.items():

    df["dynamic_hazard_index"] += (
        df[f"normalized_{feature}"]
        * config["weight"]
    )

df["dynamic_hazard_index"] = (
    df["dynamic_hazard_index"]
    .clip(0, 1)
)

df["hazard_feature_completeness"] = (
    df[normalized_columns]
    .notna()
    .mean(axis=1)
)


# ==========================================================
# 5. CLASSIFY ENVIRONMENTAL HAZARD
# ==========================================================

df["hazard_level"] = pd.cut(
    df["dynamic_hazard_index"],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=[
        "Very Low",
        "Low",
        "Moderate",
        "High",
        "Very High"
    ],
    include_lowest=True
)

df["hazard_level"] = (
    df["hazard_level"]
    .astype("string")
    .fillna("Unknown")
)


# ==========================================================
# 6. SAVE OUTPUTS
# ==========================================================

output_columns = [
    "date",
    "observation_cutoff_date"
] + list(FEATURE_CONFIG) + normalized_columns + [
    "dynamic_hazard_index",
    "hazard_feature_completeness",
    "hazard_level"
]

df[output_columns].to_csv(
    OUTPUT_DIR / "chamoli_daily_hazard.csv",
    index=False
)

summary = (
    df["hazard_level"]
    .value_counts()
    .rename_axis("hazard_level")
    .reset_index(name="day_count")
)

summary.to_csv(
    OUTPUT_DIR / "hazard_summary.csv",
    index=False
)

pd.DataFrame([
    {
        "feature": feature,
        **config
    }
    for feature, config in FEATURE_CONFIG.items()
]).to_csv(
    OUTPUT_DIR / "hazard_configuration.csv",
    index=False
)


# ==========================================================
# 7. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("DYNAMIC HAZARD ANALYSIS SUMMARY")
print("=" * 60)

print("\nTotal days:", len(df))

print(
    "Days with valid hazard scores:",
    df["dynamic_hazard_index"].notna().sum()
)

print("\nHazard distribution:")

print(summary.to_string(index=False))

print("\nDaily hazard observations:")

print(
    df[
        [
            "date",
            "dynamic_hazard_index",
            "hazard_level"
        ]
    ].to_string(index=False)
)

print("\nDynamic hazard analysis completed.")
