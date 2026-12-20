import json
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data/processed/live"
    / "live_environmental_integrated.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed/live"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_DECAY = 0.85
API_WARMUP = 30

FEATURES = [
    "forecast_rainfall_daily_mm",
    "forecast_rainfall_spatial_max_mm",
    "forecast_rainfall_sum_3d",
    "forecast_rainfall_sum_7d",
    "forecast_soil_moisture_daily",
    "forecast_soil_moisture_mean_7d",
    "forecast_antecedent_precipitation_index",
    "forecast_rainfall_3d_soil_interaction"
]

# =====================================================
# 1. LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"]).dt.normalize()

if df["date"].duplicated().any():
    raise ValueError("Duplicate observation dates.")

df = df.sort_values("date")

calendar = pd.date_range(
    df["date"].min(),
    df["date"].max(),
    freq="D"
)

df = (
    df.set_index("date")
    .reindex(calendar)
    .rename_axis("date")
    .reset_index()
)

rain = pd.to_numeric(
    df["rainfall_mean_mm"], errors="coerce"
)

rain_max = pd.to_numeric(
    df["rainfall_max_mm"], errors="coerce"
)

soil = pd.to_numeric(
    df["soil_moisture_mean"], errors="coerce"
)

rain = rain.where(
    np.isfinite(rain) & rain.ge(0)
)

rain_max = rain_max.where(
    np.isfinite(rain_max) & rain_max.ge(rain)
)

soil = soil.where(
    np.isfinite(soil) & soil.between(0, 1)
)

# =====================================================
# 2. ANTECEDENT PRECIPITATION INDEX
# =====================================================

def calculate_api(series):

    values = []
    previous = 0.0
    consecutive_days = 0

    for rainfall in series:

        if pd.isna(rainfall):
            previous = 0.0
            consecutive_days = 0
            values.append(np.nan)
            continue

        previous = API_DECAY * previous + rainfall

        consecutive_days += 1

        values.append(
            previous
            if consecutive_days >= API_WARMUP
            else np.nan
        )

    return pd.Series(values, index=series.index)


# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

features = pd.DataFrame()

features["observation_cutoff_date"] = df["date"]

features["date"] = (
    df["date"] + pd.Timedelta(days=1)
)

features["district"] = "Chamoli"

features["forecast_rainfall_daily_mm"] = rain

features["forecast_rainfall_spatial_max_mm"] = rain_max

features["forecast_rainfall_sum_3d"] = (
    rain.rolling(3, min_periods=3).sum()
)

features["forecast_rainfall_sum_7d"] = (
    rain.rolling(7, min_periods=7).sum()
)

features["forecast_soil_moisture_daily"] = soil

features["forecast_soil_moisture_mean_7d"] = (
    soil.rolling(7, min_periods=7).mean()
)

features["forecast_antecedent_precipitation_index"] = (
    calculate_api(rain)
)

features["forecast_rainfall_3d_soil_interaction"] = (
    features["forecast_rainfall_sum_3d"] * soil
)

# =====================================================
# 4. FEATURE VALIDATION
# =====================================================

features["feature_completeness"] = (
    features[FEATURES].notna().mean(axis=1)
)

features["inference_ready"] = (
    features[FEATURES].notna().all(axis=1)
)

today = pd.Timestamp(
    datetime.now(timezone.utc).date()
)

features["observation_age_days"] = (
    today - features["observation_cutoff_date"]
).dt.days

ready = features.loc[
    features["inference_ready"]
].copy()

# =====================================================
# 5. SAVE OUTPUT
# =====================================================

features.to_csv(
    OUTPUT_DIR / "live_advanced_features.csv",
    index=False
)

report = {
    "total_feature_rows": len(features),
    "inference_ready_rows": len(ready),
    "number_of_predictors": len(FEATURES),
    "features": FEATURES,
    "latest_inference_date": (
        str(ready["date"].max().date())
        if not ready.empty else None
    )
}

with open(
    OUTPUT_DIR / "live_feature_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

print("\nLIVE FEATURE ENGINEERING REPORT")

print(json.dumps(report, indent=4))

if ready.empty:
    raise RuntimeError(
        "No complete inference-ready observations."
    )

print("\nLatest inference-ready observation:")

print(ready.tail(1).T)

print("\nLive feature engineering completed.")