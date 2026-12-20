
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

STATIC_PATH = (
    BASE_DIR
    / "data/processed/susceptibility"
    / "chamoli_static_susceptibility.csv"
)

HAZARD_PATH = (
    BASE_DIR
    / "data/processed/hazard"
    / "chamoli_daily_hazard.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs/flood_risk"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. LOAD STATIC AND DYNAMIC DATA
# ==========================================================

static = pd.read_csv(
    STATIC_PATH,
    dtype={"village_lgd_code": "string"}
)

hazard = pd.read_csv(HAZARD_PATH)

hazard["date"] = pd.to_datetime(
    hazard["date"],
    errors="raise"
)

if static.empty or hazard.empty:
    raise ValueError("Input dataset is empty.")

if static["spatial_unit_id"].duplicated().any():
    raise ValueError("Duplicate spatial unit IDs.")

if hazard["date"].duplicated().any():
    raise ValueError("Duplicate hazard dates.")

print("Spatial units:", len(static))

print("Daily observations:", len(hazard))


# ==========================================================
# 3. SELECT REQUIRED COLUMNS
# ==========================================================

static_columns = [
    "spatial_unit_id",
    "village_lgd_code",
    "village_name",
    "district",
    "village_area_km2",
    "elevation_mean",
    "slope_mean",
    "twi_mean",
    "distance_to_stream_mean",
    "static_susceptibility_index",
    "susceptibility_level"
]

hazard_columns = [
    "date",
    "observation_cutoff_date",
    "forecast_rainfall_daily_mm",
    "forecast_rainfall_sum_3d",
    "forecast_rainfall_sum_7d",
    "forecast_soil_moisture_daily",
    "forecast_antecedent_precipitation_index",
    "dynamic_hazard_index",
    "hazard_level"
]

static = static[static_columns].copy()

hazard = hazard[hazard_columns].copy()


# ==========================================================
# 4. SPATIOTEMPORAL MERGE
# ==========================================================

df = static.merge(
    hazard,
    how="cross"
)

print("Spatiotemporal observations:", len(df))


# ==========================================================
# 5. CALCULATE COMPOSITE FLOOD RISK INDEX
# ==========================================================

df["flood_risk_index"] = (
    df["static_susceptibility_index"]
    * df["dynamic_hazard_index"]
).clip(0, 1)

# Missing environmental observations remain unknown.

df["risk_level"] = pd.cut(
    df["flood_risk_index"],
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

df["risk_level"] = (
    df["risk_level"]
    .astype("string")
    .fillna("Unknown")
)

df["score_status"] = np.where(
    df["flood_risk_index"].notna(),
    "provisional_index",
    "insufficient_data"
)

df["environmental_spatial_scale"] = "district"


# ==========================================================
# 6. DAILY RISK RANKING
# ==========================================================

df["daily_risk_rank"] = (
    df.groupby("date")["flood_risk_index"]
    .rank(
        ascending=False,
        method="min"
    )
)

df = df.sort_values(
    ["date", "flood_risk_index"],
    ascending=[True, False]
)


# ==========================================================
# 7. DAILY DISTRICT SUMMARY
# ==========================================================

daily_summary = (
    df.groupby("date")
    .agg(
        mean_risk=("flood_risk_index", "mean"),
        maximum_risk=("flood_risk_index", "max"),
        minimum_risk=("flood_risk_index", "min"),
        spatial_units=("spatial_unit_id", "count"),
        valid_scores=("flood_risk_index", "count"),
        high_risk_units=(
            "risk_level",
            lambda x: x.isin(
                ["High", "Very High"]
            ).sum()
        )
    )
    .reset_index()
)

daily_summary["unknown_units"] = (
    daily_summary["spatial_units"]
    - daily_summary["valid_scores"]
)


# ==========================================================
# 8. LATEST AVAILABLE RISK SNAPSHOT
# ==========================================================

valid_dates = df.loc[
    df["flood_risk_index"].notna(),
    "date"
]

if valid_dates.empty:

    latest_date = None

    latest = df.iloc[0:0].copy()

else:

    latest_date = valid_dates.max()

    latest = df[
        df["date"].eq(latest_date)
    ].copy()

    latest = latest.sort_values(
        "flood_risk_index",
        ascending=False
    )


# ==========================================================
# 9. SAVE OUTPUT FILES
# ==========================================================

df.to_csv(
    OUTPUT_DIR / "chamoli_spatiotemporal_risk.csv",
    index=False
)

daily_summary.to_csv(
    OUTPUT_DIR / "chamoli_daily_risk_summary.csv",
    index=False
)

latest.to_csv(
    OUTPUT_DIR / "latest_village_risk.csv",
    index=False
)

latest[
    latest["risk_level"].isin(
        ["High", "Very High"]
    )
].to_csv(
    OUTPUT_DIR / "high_risk_villages.csv",
    index=False
)


# ==========================================================
# 10. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("COMPOSITE FLOOD RISK SUMMARY")
print("=" * 60)

print("Total observations:", len(df))

print(
    "Valid risk scores:",
    df["flood_risk_index"].notna().sum()
)

print("\nRisk category distribution:")

print(df["risk_level"].value_counts())

print("\nLatest available date:", latest_date)

print("\nTop 10 spatial units:")

print(
    latest[
        [
            "village_name",
            "static_susceptibility_index",
            "dynamic_hazard_index",
            "flood_risk_index",
            "risk_level"
        ]
    ].head(10).to_string(index=False)
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nComposite flood risk scoring completed.")
