
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = (
    BASE_DIR
    / "data/raw/historical_environmental"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/historical_environmental"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

START_DATE = "2015-04-01"
END_DATE = "2023-12-31"

YEARS = range(2015, 2024)

EXPECTED_DATES = pd.date_range(
    START_DATE,
    END_DATE,
    freq="D"
)


# ==========================================================
# 2. LOAD YEARLY CSV FILES
# ==========================================================

def load_yearly_files(folder, prefix):

    frames = []

    for year in YEARS:

        path = folder / f"{prefix}_{year}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_csv(path)

        frame["date"] = pd.to_datetime(
            frame["date"],
            errors="raise"
        ).dt.normalize()

        if not frame["date"].dt.year.eq(year).all():
            raise ValueError(
                f"Unexpected dates in {path.name}"
            )

        frames.append(frame)

        print(
            f"Loaded {path.name}: "
            f"{len(frame)} records"
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    if df["date"].duplicated().any():

        duplicates = df[
            df["date"].duplicated(keep=False)
        ]

        print(duplicates)

        raise ValueError(
            "Duplicate dates detected."
        )

    df = df.sort_values("date")

    missing_dates = EXPECTED_DATES.difference(
        df["date"]
    )

    print(
        "Missing calendar dates:",
        len(missing_dates)
    )

    df = (
        df.set_index("date")
        .reindex(EXPECTED_DATES)
    )

    df.index.name = "date"

    return df.reset_index()


# ==========================================================
# 3. LOAD RAINFALL DATA
# ==========================================================

print("\nLoading historical rainfall data...")

rainfall = load_yearly_files(

    RAW_DIR / "rainfall",

    "chamoli_rainfall"

)


# ==========================================================
# 4. LOAD SOIL MOISTURE DATA
# ==========================================================

print("\nLoading historical soil moisture data...")

soil = load_yearly_files(

    RAW_DIR / "soil_moisture",

    "chamoli_soil_moisture"

)


# ==========================================================
# 5. CLEAN INVALID VALUES
# ==========================================================

rainfall = rainfall.replace(
    [-9999, -999, np.inf, -np.inf],
    np.nan
)

soil = soil.replace(
    [-9999, -999, np.inf, -np.inf],
    np.nan
)

rainfall_columns = [
    "rainfall_mean_mm",
    "rainfall_max_mm"
]

for column in rainfall_columns:

    rainfall[column] = pd.to_numeric(
        rainfall[column],
        errors="coerce"
    )

    rainfall[column] = rainfall[column].where(
        rainfall[column] >= 0
    )

soil_columns = [
    "soil_moisture_mean",
    "soil_moisture_median",
    "soil_moisture_min",
    "soil_moisture_max"
]

for column in soil_columns:

    soil[column] = pd.to_numeric(
        soil[column],
        errors="coerce"
    )

    soil[column] = soil[column].where(
        soil[column].between(0, 1)
    )


# ==========================================================
# 6. CHECK OBSERVATION QUALITY
# ==========================================================

rainfall["image_count"] = pd.to_numeric(
    rainfall["image_count"],
    errors="coerce"
)

rainfall["valid_pixel_count"] = pd.to_numeric(
    rainfall["valid_pixel_count"],
    errors="coerce"
)

soil["soil_moisture_count"] = pd.to_numeric(
    soil["soil_moisture_count"],
    errors="coerce"
)

valid_rainfall = (
    rainfall["image_count"].eq(48)
    & rainfall["valid_pixel_count"].gt(0)
)

valid_soil = soil[
    "soil_moisture_count"
].gt(0)

rainfall.loc[
    ~valid_rainfall,
    rainfall_columns
] = np.nan

soil.loc[
    ~valid_soil,
    soil_columns + ["soil_moisture_stdDev"]
] = np.nan


# ==========================================================
# 7. GENERATE DATA QUALITY REPORT
# ==========================================================

def quality_report(df, dataset_name):

    report = pd.DataFrame({

        "dataset": dataset_name,

        "column": df.columns,

        "missing_count":
            df.isna().sum().values,

        "missing_percentage":
            df.isna().mean().values * 100

    })

    return report


report = pd.concat([

    quality_report(
        rainfall,
        "rainfall"
    ),

    quality_report(
        soil,
        "soil_moisture"
    )

], ignore_index=True)


# ==========================================================
# 8. SAVE CONSOLIDATED DATASETS
# ==========================================================

rainfall.to_csv(

    OUTPUT_DIR
    / "chamoli_historical_rainfall.csv",

    index=False

)

soil.to_csv(

    OUTPUT_DIR
    / "chamoli_historical_soil_moisture.csv",

    index=False

)

report.to_csv(

    OUTPUT_DIR
    / "environmental_data_quality_report.csv",

    index=False

)


# ==========================================================
# 9. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 65)

print("HISTORICAL ENVIRONMENTAL DATA SUMMARY")

print("=" * 65)

print("\nStart date:", START_DATE)

print("End date:", END_DATE)

print("Expected calendar days:", len(EXPECTED_DATES))

print("\nRainfall observations:", len(rainfall))

print("Soil moisture observations:", len(soil))

print(
    "Valid rainfall days:",
    rainfall["rainfall_mean_mm"].notna().sum()
)

print(
    "Valid soil moisture days:",
    soil["soil_moisture_mean"].notna().sum()
)

print(
    "Days with both measurements:",
    (
        rainfall["rainfall_mean_mm"].notna()
        & soil["soil_moisture_mean"].notna()
    ).sum()
)

print("\nRainfall statistics:")

print(
    rainfall["rainfall_mean_mm"].describe()
)

print("\nSoil moisture statistics:")

print(
    soil["soil_moisture_mean"].describe()
)

print("\nMissing value report:")

print(report.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nHistorical data validation completed.")
