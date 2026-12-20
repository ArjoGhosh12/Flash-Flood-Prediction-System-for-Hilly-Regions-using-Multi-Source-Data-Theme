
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

DYNAMIC_PATH = (

    BASE_DIR

    / "data/processed/ml_hazard"

    / "chamoli_ml_daily_hazard.csv"

)

OUTPUT_DIR = (

    BASE_DIR

    / "outputs/ml_spatial_hazard"

)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# None selects the latest available historical date.
SELECTED_DATE = None

# Example:
# SELECTED_DATE = "2023-08-13"


# ==========================================================
# 2. LOAD STATIC AND DYNAMIC DATA
# ==========================================================

static = pd.read_csv(STATIC_PATH)

dynamic = pd.read_csv(DYNAMIC_PATH)

dynamic["date"] = pd.to_datetime(
    dynamic["date"],
    errors="raise"
)

print("Static dataset:", static.shape)

print("Dynamic dataset:", dynamic.shape)

required = [

    "spatial_unit_id",

    "village_name",

    "static_susceptibility_index"

]

for column in required:

    if column not in static.columns:

        raise ValueError(
            f"Missing static column: {column}"
        )

if static["spatial_unit_id"].duplicated().any():

    raise ValueError(
        "Duplicate spatial unit IDs."
    )

if dynamic["date"].duplicated().any():

    raise ValueError(
        "Duplicate dynamic hazard dates."
    )


# ==========================================================
# 3. SELECT PREDICTION DATE
# ==========================================================

available = dynamic.loc[
    dynamic["ml_hazard_score"].notna()
]

if available.empty:

    raise ValueError(
        "No available ML hazard scores."
    )

if SELECTED_DATE is None:

    selected_date = available["date"].max()

else:

    selected_date = pd.Timestamp(
        SELECTED_DATE
    )

selected = dynamic.loc[
    dynamic["date"].eq(selected_date)
]

if selected.empty:

    raise ValueError(
        f"Date unavailable: {selected_date}"
    )

if selected["ml_hazard_score"].isna().any():

    raise ValueError(
        "Insufficient data for selected date."
    )

print("Selected date:", selected_date.date())

print(
    "District ML hazard score:",
    selected["ml_hazard_score"].iloc[0]
)


# ==========================================================
# 4. SPATIOTEMPORAL INTEGRATION
# ==========================================================

dynamic_columns = [

    "date",

    "observation_cutoff_date",

    "ml_hazard_score",

    "ml_hazard_level",

    "ml_predicted_label",

    "ml_feature_completeness",

    "prediction_period",

    "model_name"

]

result = static.merge(

    selected[dynamic_columns],

    how="cross"

)

print("Integrated dataset:", result.shape)


# ==========================================================
# 5. VALIDATE COMPONENT SCORES
# ==========================================================

result["static_susceptibility_index"] = (
    pd.to_numeric(

        result["static_susceptibility_index"],

        errors="coerce"

    )
)

valid = (

    result["static_susceptibility_index"]
    .between(0, 1)

    & result["ml_hazard_score"]
    .between(0, 1)

)


# ==========================================================
# 6. COMPOSITE HAZARD INDEX
# ==========================================================

result["composite_hazard_index"] = np.nan

result.loc[valid, "composite_hazard_index"] = (

    result.loc[
        valid,
        "static_susceptibility_index"
    ]

    * result.loc[
        valid,
        "ml_hazard_score"
    ]

)


# ==========================================================
# 7. HAZARD LEVEL CLASSIFICATION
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


result["composite_hazard_level"] = (

    result["composite_hazard_index"]

    .apply(classify_hazard)

)

result["environmental_spatial_scale"] = (
    "district"
)

result["assessment_status"] = np.where(

    valid,

    "Available",

    "Insufficient Data"

)


# ==========================================================
# 8. RANK SPATIAL UNITS
# ==========================================================

result["hazard_rank"] = (

    result["composite_hazard_index"]

    .rank(
        method="min",
        ascending=False
    )

    .astype("Int64")

)

result = result.sort_values(

    "composite_hazard_index",

    ascending=False,

    na_position="last"

)


# ==========================================================
# 9. SAVE RESULTS
# ==========================================================

result.to_csv(

    OUTPUT_DIR / "village_ml_hazard.csv",

    index=False

)

high_hazard = result.loc[

    result["composite_hazard_level"].isin([

        "High",

        "Very High"

    ])

]

high_hazard.to_csv(

    OUTPUT_DIR / "high_hazard_villages.csv",

    index=False

)


# ==========================================================
# 10. GENERATE SUMMARY
# ==========================================================

summary = (

    result["composite_hazard_level"]

    .value_counts()

    .rename_axis("hazard_level")

    .reset_index(name="spatial_unit_count")

)

summary.to_csv(

    OUTPUT_DIR / "village_hazard_summary.csv",

    index=False

)

print("\nVillage hazard distribution:")

print(summary.to_string(index=False))

print("\nTop 20 susceptible spatial units:")

print(

    result[[

        "village_name",

        "static_susceptibility_index",

        "ml_hazard_score",

        "composite_hazard_index",

        "composite_hazard_level"

    ]].head(20).to_string(index=False)

)

print("\nSpatial hazard integration completed.")

print("Output directory:", OUTPUT_DIR)
