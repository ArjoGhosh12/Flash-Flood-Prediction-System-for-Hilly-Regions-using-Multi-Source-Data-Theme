
import numpy as np
import pandas as pd
from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/integrated/historical"

INPUT_PATH = DATA_DIR / "chamoli_historical_integrated.csv"

OUTPUT_DIR = DATA_DIR / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAGS = [1, 2, 3, 5, 7, 14]
WINDOWS = [3, 5, 7, 14, 30]

API_DECAY = 0.85
API_WARMUP = 30
WET_DAY_THRESHOLD = 1.0
FORECAST_HORIZON = 1


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if not df["date"].diff().dropna().eq(
    pd.Timedelta(days=1)
).all():
    raise ValueError("Non-continuous daily calendar.")

print("Input dataset:", df.shape)


# ==========================================================
# 3. CLEAN ENVIRONMENTAL VARIABLES
# ==========================================================

def numeric(column):

    return pd.to_numeric(
        df[column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


rain = numeric("rainfall_mean_mm")
rain = rain.where(rain >= 0)

rain_max = numeric("rainfall_max_mm")
rain_max = rain_max.where(rain_max >= 0)

soil = numeric("soil_moisture_mean")
soil = soil.where(soil.between(0, 1))

features = pd.DataFrame(index=df.index)

features["rainfall_daily_mm"] = rain
features["rainfall_spatial_max_mm"] = rain_max
features["soil_moisture_daily"] = soil


# ==========================================================
# 4. LAG FEATURES
# ==========================================================

for lag in LAGS:

    features[f"rainfall_lag_{lag}d"] = (
        rain.shift(lag)
    )

    features[f"soil_moisture_lag_{lag}d"] = (
        soil.shift(lag)
    )


# ==========================================================
# 5. ROLLING RAINFALL STATISTICS
# ==========================================================

for window in WINDOWS:

    rolling = rain.rolling(
        window=window,
        min_periods=window
    )

    features[f"rainfall_sum_{window}d"] = (
        rolling.sum()
    )

    features[f"rainfall_mean_{window}d"] = (
        rolling.mean()
    )

    features[f"rainfall_max_{window}d"] = (
        rolling.max()
    )

    features[f"rainfall_std_{window}d"] = (
        rolling.std()
    )

    features[f"rainfall_spatial_max_{window}d"] = (
        rain_max.rolling(
            window,
            min_periods=window
        ).max()
    )


# ==========================================================
# 6. ROLLING SOIL MOISTURE STATISTICS
# ==========================================================

for window in WINDOWS:

    rolling = soil.rolling(
        window=window,
        min_periods=window
    )

    features[f"soil_moisture_mean_{window}d"] = (
        rolling.mean()
    )

    features[f"soil_moisture_max_{window}d"] = (
        rolling.max()
    )

    features[f"soil_moisture_std_{window}d"] = (
        rolling.std()
    )


# ==========================================================
# 7. ANTECEDENT PRECIPITATION INDEX
# ==========================================================

def calculate_api(series, decay, warmup):

    result = []

    previous_api = 0.0
    consecutive_valid = 0

    for value in series:

        if pd.isna(value):

            previous_api = 0.0
            consecutive_valid = 0

            result.append(np.nan)
            continue

        previous_api = (
            value + decay * previous_api
        )

        consecutive_valid += 1

        if consecutive_valid >= warmup:
            result.append(previous_api)
        else:
            result.append(np.nan)

    return pd.Series(
        result,
        index=series.index
    )


features["antecedent_precipitation_index"] = (
    calculate_api(
        rain,
        API_DECAY,
        API_WARMUP
    )
)


# ==========================================================
# 8. ENVIRONMENTAL CHANGE FEATURES
# ==========================================================

for period in [1, 3, 7]:

    features[f"rainfall_change_{period}d"] = (
        rain.diff(period)
    )

    features[f"soil_moisture_change_{period}d"] = (
        soil.diff(period)
    )


# ==========================================================
# 9. CONSECUTIVE WET DAYS
# ==========================================================

wet_days = []
count = 0
known = False

for value in rain:

    if pd.isna(value):

        count = 0
        known = False
        wet_days.append(np.nan)

    elif value < WET_DAY_THRESHOLD:

        count = 0
        known = True
        wet_days.append(0)

    elif known:

        count += 1
        wet_days.append(count)

    else:

        # The beginning of the wet spell is unknown.
        wet_days.append(np.nan)


features["consecutive_wet_days"] = wet_days


# ==========================================================
# 10. HISTORICAL EXTREME RAINFALL
# ==========================================================

# Thresholds use only earlier observations.
# No full-dataset percentile calculation.

historical_rain = rain.shift(1)

rain_p90 = historical_rain.expanding(
    min_periods=90
).quantile(0.90)

rain_p95 = historical_rain.expanding(
    min_periods=90
).quantile(0.95)

features["historical_rainfall_p90"] = rain_p90

features["historical_rainfall_p95"] = rain_p95

features["extreme_rainfall_p90"] = (
    rain.gt(rain_p90)
    .astype(float)
    .where(rain.notna() & rain_p90.notna())
)

features["extreme_rainfall_p95"] = (
    rain.gt(rain_p95)
    .astype(float)
    .where(rain.notna() & rain_p95.notna())
)


# ==========================================================
# 11. INTERACTION FEATURES
# ==========================================================

features["rainfall_soil_interaction"] = (
    rain * soil
)

features["rainfall_3d_soil_interaction"] = (
    features["rainfall_sum_3d"] * soil
)

features["rainfall_7d_soil_interaction"] = (
    features["rainfall_sum_7d"] * soil
)

features["rainfall_14d_soil_interaction"] = (
    features["rainfall_sum_14d"] * soil
)

features["api_soil_interaction"] = (
    features["antecedent_precipitation_index"]
    * soil
)

features["rainfall_max_soil_interaction"] = (
    rain_max * soil
)


# ==========================================================
# 12. SHIFT ENVIRONMENTAL FEATURES
# ==========================================================

# Predict flood occurrence on day t using
# observations from day t-1 or earlier.

forecast_features = features.shift(
    FORECAST_HORIZON
)

forecast_features = forecast_features.add_prefix(
    "forecast_"
)


# ==========================================================
# 13. SEASONAL FEATURES
# ==========================================================

month = df["date"].dt.month
day_of_year = df["date"].dt.dayofyear

days_in_year = np.where(
    df["date"].dt.is_leap_year,
    366,
    365
)

calendar = pd.DataFrame({

    "month_sin":
        np.sin(2 * np.pi * (month - 1) / 12),

    "month_cos":
        np.cos(2 * np.pi * (month - 1) / 12),

    "day_of_year_sin":
        np.sin(
            2 * np.pi
            * (day_of_year - 1)
            / days_in_year
        ),

    "day_of_year_cos":
        np.cos(
            2 * np.pi
            * (day_of_year - 1)
            / days_in_year
        ),

    "is_monsoon":
        month.isin([6, 7, 8, 9]).astype(int)

})


# ==========================================================
# 14. COMBINE ALL PREDICTORS
# ==========================================================

predictors = pd.concat(
    [forecast_features, calendar],
    axis=1
)

predictors = predictors.replace(
    [np.inf, -np.inf],
    np.nan
)

feature_names = predictors.columns.tolist()


# ==========================================================
# 15. PRESERVE TARGET AND METADATA
# ==========================================================

metadata_columns = [

    "date",
    "district",
    "flood_label",
    "provisional_label",
    "label_status",
    "episode_id",
    "excluded_period"

]

metadata = df[metadata_columns].copy()

metadata["observation_cutoff_date"] = (
    metadata["date"]
    - pd.Timedelta(days=FORECAST_HORIZON)
)

dataset = pd.concat(
    [metadata, predictors],
    axis=1
)

dataset["feature_completeness"] = (
    predictors.notna().mean(axis=1)
)

dataset["environmental_feature_completeness"] = (
    forecast_features.notna().mean(axis=1)
)


# ==========================================================
# 16. GENERATE FEATURE MANIFEST
# ==========================================================

manifest = pd.DataFrame({

    "feature": feature_names,

    "role": "predictor",

    "forecast_horizon_days": FORECAST_HORIZON

})

manifest["feature_group"] = np.where(

    manifest["feature"].str.startswith("forecast_"),

    "environmental",

    "calendar"

)


# ==========================================================
# 17. MISSING VALUE REPORT
# ==========================================================

missing_report = pd.DataFrame({

    "feature": feature_names,

    "missing_count":
        predictors.isna().sum().values,

    "missing_percentage":
        predictors.isna().mean().values * 100,

    "available_count":
        predictors.notna().sum().values

}).sort_values(
    "missing_percentage",
    ascending=False
)


# ==========================================================
# 18. POSITIVE EVENT FEATURE AUDIT
# ==========================================================

positive_events = dataset[
    dataset["flood_label"].eq(1)
].copy()

audit_columns = [

    "date",
    "episode_id",
    "observation_cutoff_date",
    "forecast_rainfall_daily_mm",
    "forecast_rainfall_sum_3d",
    "forecast_rainfall_sum_7d",
    "forecast_soil_moisture_daily",
    "forecast_antecedent_precipitation_index",
    "environmental_feature_completeness"

]

print("\nPositive event feature audit:")

print(
    positive_events[audit_columns]
    .to_string(index=False)
)


# ==========================================================
# 19. SAVE OUTPUT FILES
# ==========================================================

dataset.to_csv(

    OUTPUT_DIR
    / "chamoli_historical_advanced_features.csv",

    index=False

)

manifest.to_csv(

    OUTPUT_DIR
    / "historical_feature_manifest.csv",

    index=False

)

missing_report.to_csv(

    OUTPUT_DIR
    / "historical_feature_missing_report.csv",

    index=False

)

positive_events.to_csv(

    OUTPUT_DIR
    / "positive_event_feature_audit.csv",

    index=False

)


# ==========================================================
# 20. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("ADVANCED FEATURE ENGINEERING SUMMARY")

print("=" * 60)

print("Dataset shape:", dataset.shape)

print("Total predictors:", len(feature_names))

print(
    "Environmental predictors:",
    len(forecast_features.columns)
)

print(
    "Calendar predictors:",
    len(calendar.columns)
)

print(
    "Confirmed positive days:",
    len(positive_events)
)

print(
    "Mean feature completeness:",
    round(
        dataset["feature_completeness"].mean(),
        4
    )
)

print("\nMissing value report:")

print(missing_report.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nAdvanced feature engineering completed.")
