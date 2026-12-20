
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data/integrated/spatial/chamoli_static_features.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed/susceptibility"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_CONFIG = {
    "twi_mean": {
        "weight": 0.25,
        "inverse": False
    },
    "distance_to_stream_mean": {
        "weight": 0.25,
        "inverse": True
    },
    "flow_accumulation_log_mean": {
        "weight": 0.20,
        "inverse": False
    },
    "area_within_250m_stream_pct": {
        "weight": 0.15,
        "inverse": False
    },
    "elevation_mean": {
        "weight": 0.10,
        "inverse": True
    },
    "slope_mean": {
        "weight": 0.05,
        "inverse": True
    }
}


# ==========================================================
# 2. LOAD STATIC FEATURES
# ==========================================================

df = pd.read_csv(
    INPUT_PATH,
    dtype={"village_lgd_code": "string"}
)

print("Spatial records:", len(df))

missing_columns = (
    set(FEATURE_CONFIG) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df.empty:
    raise ValueError("Static dataset is empty.")

if df["spatial_unit_id"].duplicated().any():
    raise ValueError("Duplicate spatial unit IDs.")


# ==========================================================
# 3. NORMALIZATION FUNCTION
# ==========================================================

def normalize(series, inverse=False):

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    minimum = series.min()
    maximum = series.max()

    if pd.isna(minimum) or pd.isna(maximum):
        return series * np.nan

    if maximum == minimum:

        normalized = pd.Series(
            0.5,
            index=series.index
        ).where(series.notna())

    else:

        normalized = (
            (series - minimum)
            / (maximum - minimum)
        )

    if inverse:
        normalized = 1 - normalized

    return normalized.clip(0, 1)


# ==========================================================
# 4. NORMALIZE STATIC FEATURES
# ==========================================================

normalized_columns = []

for feature, config in FEATURE_CONFIG.items():

    column = f"normalized_{feature}"

    df[column] = normalize(
        df[feature],
        inverse=config["inverse"]
    )

    normalized_columns.append(column)

    print(f"Normalized: {feature}")


# ==========================================================
# 5. CALCULATE WEIGHTED SUSCEPTIBILITY
# ==========================================================

df["static_susceptibility_index"] = 0.0

for feature, config in FEATURE_CONFIG.items():

    df["static_susceptibility_index"] += (
        df[f"normalized_{feature}"]
        * config["weight"]
    )

df["static_susceptibility_index"] = (
    df["static_susceptibility_index"]
    .clip(0, 1)
)

df["susceptibility_feature_completeness"] = (
    df[normalized_columns]
    .notna()
    .mean(axis=1)
)


# ==========================================================
# 6. CLASSIFY SUSCEPTIBILITY
# ==========================================================

df["susceptibility_level"] = pd.cut(
    df["static_susceptibility_index"],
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

df["susceptibility_level"] = (
    df["susceptibility_level"]
    .astype("string")
    .fillna("Unknown")
)


# ==========================================================
# 7. RANK SPATIAL UNITS
# ==========================================================

df["susceptibility_rank"] = (
    df["static_susceptibility_index"]
    .rank(
        ascending=False,
        method="min"
    )
)

df = df.sort_values(
    "static_susceptibility_index",
    ascending=False
)


# ==========================================================
# 8. SAVE OUTPUTS
# ==========================================================

df.to_csv(
    OUTPUT_DIR / "chamoli_static_susceptibility.csv",
    index=False
)

summary = (
    df["susceptibility_level"]
    .value_counts()
    .rename_axis("susceptibility_level")
    .reset_index(name="spatial_unit_count")
)

summary.to_csv(
    OUTPUT_DIR / "susceptibility_summary.csv",
    index=False
)

pd.DataFrame([
    {
        "feature": feature,
        "weight": config["weight"],
        "inverse": config["inverse"]
    }
    for feature, config in FEATURE_CONFIG.items()
]).to_csv(
    OUTPUT_DIR / "susceptibility_weights.csv",
    index=False
)


# ==========================================================
# 9. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("STATIC FLOOD SUSCEPTIBILITY SUMMARY")
print("=" * 60)

print("\nSusceptibility distribution:")

print(summary.to_string(index=False))

print("\nTop 10 susceptible spatial units:")

print(
    df[
        [
            "spatial_unit_id",
            "village_name",
            "static_susceptibility_index",
            "susceptibility_level"
        ]
    ].head(10).to_string(index=False)
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nStatic susceptibility analysis completed.")
