
import json
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data/raw/live"

OUTPUT_DIR = BASE_DIR / "data/processed/live"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 1. LOAD DATA
# ==========================================================

rainfall = pd.read_csv(
    RAW_DIR / "live_rainfall.csv"
)

soil = pd.read_csv(
    RAW_DIR / "live_soil_moisture.csv"
)

for frame in [rainfall, soil]:

    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="raise"
    ).dt.normalize()

    if frame["date"].duplicated().any():
        raise ValueError("Duplicate dates found.")


# ==========================================================
# 2. INTEGRATE DATA
# ==========================================================

df = rainfall.merge(
    soil,
    on="date",
    how="outer",
    validate="one_to_one"
)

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


# ==========================================================
# 3. NUMERIC VALIDATION
# ==========================================================

numeric_columns = [
    "rainfall_mean_mm",
    "rainfall_max_mm",
    "rainfall_image_count",
    "rainfall_valid_pixel_count",
    "soil_moisture_mean",
    "soil_moisture_image_count",
    "soil_moisture_valid_pixel_count"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


# ==========================================================
# 4. RAINFALL QUALITY
# ==========================================================

rain_valid = (
    df["rainfall_image_count"].eq(48)
    & df["rainfall_valid_pixel_count"].gt(0)
    & df["rainfall_mean_mm"].ge(0)
    & df["rainfall_max_mm"].ge(
        df["rainfall_mean_mm"]
    )
)

df.loc[
    ~rain_valid,
    ["rainfall_mean_mm", "rainfall_max_mm"]
] = np.nan


# ==========================================================
# 5. SOIL MOISTURE QUALITY
# ==========================================================

soil_valid = (
    df["soil_moisture_image_count"].gt(0)
    & df["soil_moisture_valid_pixel_count"].gt(0)
    & df["soil_moisture_mean"].between(0, 1)
)

df.loc[
    ~soil_valid,
    "soil_moisture_mean"
] = np.nan


# ==========================================================
# 6. DATA COMPLETENESS
# ==========================================================

df["rainfall_available"] = rain_valid

df["soil_moisture_available"] = soil_valid

df["complete_environmental_data"] = (
    rain_valid & soil_valid
)

df["district"] = "Chamoli"

complete = df.loc[
    df["complete_environmental_data"]
]

today = pd.Timestamp(
    datetime.now(timezone.utc).date()
)

latest = (
    complete["date"].max()
    if not complete.empty
    else None
)

age_days = (
    int((today - latest).days)
    if latest is not None
    else None
)


# ==========================================================
# 7. EXPORT
# ==========================================================

df.to_csv(
    OUTPUT_DIR / "live_environmental_integrated.csv",
    index=False
)

report = {
    "total_days": len(df),

    "valid_rainfall_days":
        int(rain_valid.sum()),

    "valid_soil_moisture_days":
        int(soil_valid.sum()),

    "complete_days":
        len(complete),

    "latest_complete_date": (
        latest.strftime("%Y-%m-%d")
        if latest is not None
        else None
    ),

    "latest_complete_date_age_days": age_days
}

with open(
    OUTPUT_DIR / "live_data_quality_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\nLIVE ENVIRONMENTAL DATA QUALITY")

print(json.dumps(report, indent=4))

print("\nLatest observations:")

print(
    df[[
        "date",
        "rainfall_mean_mm",
        "rainfall_max_mm",
        "soil_moisture_mean",
        "complete_environmental_data"
    ]].tail(10).to_string(index=False)
)

if complete.empty:

    raise RuntimeError(
        "No complete environmental observations."
    )

print("\nEnvironmental validation completed.")
