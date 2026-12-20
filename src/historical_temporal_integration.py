
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_DIR = (
    BASE_DIR
    / "data/processed/historical_environmental"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/integrated/historical"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAINFALL_PATH = (
    ENV_DIR / "chamoli_historical_rainfall.csv"
)

SOIL_PATH = (
    ENV_DIR / "chamoli_historical_soil_moisture.csv"
)

LABEL_PATH = (
    OUTPUT_DIR / "chamoli_historical_labels.csv"
)

START_DATE = "2015-04-01"
END_DATE = "2023-12-31"

EXPECTED_DATES = pd.date_range(
    START_DATE,
    END_DATE,
    freq="D"
)


# ==========================================================
# 2. DATA LOADING FUNCTION
# ==========================================================

def load_dataset(path, name):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if "date" not in df.columns:
        raise ValueError(
            f"{name}: Missing date column."
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    if df["date"].duplicated().any():
        raise ValueError(
            f"{name}: Duplicate dates detected."
        )

    df = df.sort_values("date")

    print(f"\n{name}")
    print("Records:", len(df))
    print("Start:", df["date"].min())
    print("End:", df["date"].max())

    return df


# ==========================================================
# 3. LOAD DATASETS
# ==========================================================

rainfall = load_dataset(
    RAINFALL_PATH,
    "Historical rainfall"
)

soil = load_dataset(
    SOIL_PATH,
    "Historical soil moisture"
)

labels = load_dataset(
    LABEL_PATH,
    "Historical flood labels"
)


# ==========================================================
# 4. STANDARDIZE COLUMN NAMES
# ==========================================================

rainfall = rainfall.rename(columns={

    "image_count":
        "rainfall_image_count",

    "valid_pixel_count":
        "rainfall_valid_pixel_count"

})

soil = soil.rename(columns={

    "image_count":
        "soil_moisture_image_count",

    "soil_moisture_count":
        "soil_moisture_valid_pixel_count",

    "soil_moisture_stdDev":
        "soil_moisture_std"

})


# ==========================================================
# 5. VALIDATE REQUIRED COLUMNS
# ==========================================================

def validate_columns(df, columns, name):

    missing = [
        column for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: Missing columns: {missing}"
        )


validate_columns(

    rainfall,

    [
        "date",
        "rainfall_mean_mm",
        "rainfall_max_mm"
    ],

    "Rainfall"

)

validate_columns(

    soil,

    [
        "date",
        "soil_moisture_mean",
        "soil_moisture_median",
        "soil_moisture_min",
        "soil_moisture_max"
    ],

    "Soil moisture"

)

validate_columns(

    labels,

    [
        "date",
        "flood_label",
        "provisional_label",
        "label_status",
        "episode_id",
        "excluded_period"
    ],

    "Flood labels"

)


# ==========================================================
# 6. CREATE COMPLETE DAILY CALENDAR
# ==========================================================

master = pd.DataFrame({
    "date": EXPECTED_DATES
})

print(
    "\nExpected calendar days:",
    len(master)
)


# ==========================================================
# 7. MERGE HISTORICAL RAINFALL
# ==========================================================

master = master.merge(

    rainfall,

    on="date",

    how="left",

    validate="one_to_one"

)

print(
    "Rainfall integration completed:",
    master.shape
)


# ==========================================================
# 8. MERGE HISTORICAL SOIL MOISTURE
# ==========================================================

master = master.merge(

    soil,

    on="date",

    how="left",

    validate="one_to_one"

)

print(
    "Soil moisture integration completed:",
    master.shape
)


# ==========================================================
# 9. MERGE HISTORICAL FLOOD LABELS
# ==========================================================

master = master.merge(

    labels,

    on="date",

    how="left",

    validate="one_to_one"

)

print(
    "Flood label integration completed:",
    master.shape
)


# ==========================================================
# 10. CLEAN INVALID ENVIRONMENTAL VALUES
# ==========================================================

rainfall_features = [

    "rainfall_mean_mm",
    "rainfall_max_mm"

]

soil_features = [

    "soil_moisture_mean",
    "soil_moisture_median",
    "soil_moisture_min",
    "soil_moisture_max"

]

for column in rainfall_features:

    master[column] = pd.to_numeric(
        master[column],
        errors="coerce"
    )

    master[column] = (
        master[column]
        .replace([np.inf, -np.inf], np.nan)
    )

    master[column] = master[column].where(
        master[column] >= 0
    )


for column in soil_features:

    master[column] = pd.to_numeric(
        master[column],
        errors="coerce"
    )

    master[column] = master[column].where(
        master[column].between(0, 1)
    )


# ==========================================================
# 11. VALIDATE FLOOD LABELS
# ==========================================================

for column in [
    "flood_label",
    "provisional_label"
]:

    numeric = pd.to_numeric(
        master[column],
        errors="raise"
    )

    invalid = (
        numeric.notna()
        & ~numeric.isin([0, 1])
    )

    if invalid.any():
        raise ValueError(
            f"Invalid values in {column}"
        )

    master[column] = numeric.astype("Int64")


master["label_status"] = (
    master["label_status"]
    .fillna("unknown")
)

master["episode_id"] = (
    master["episode_id"]
    .fillna("")
)

# Missing exclusion status is treated conservatively.

master["excluded_period"] = (
    master["excluded_period"]
    .astype("string")
    .str.lower()
    .map({"true": True, "false": False})
    .fillna(True)
    .astype(bool)
)

master["district"] = "Chamoli"


# ==========================================================
# 12. CALENDAR FEATURES
# ==========================================================

master["year"] = master["date"].dt.year

master["month"] = master["date"].dt.month

master["day"] = master["date"].dt.day

master["day_of_year"] = (
    master["date"].dt.dayofyear
)

master["is_monsoon"] = (
    master["month"]
    .isin([6, 7, 8, 9])
    .astype(int)
)


# ==========================================================
# 13. CYCLICAL TIME FEATURES
# ==========================================================

master["month_sin"] = np.sin(
    2 * np.pi * (master["month"] - 1) / 12
)

master["month_cos"] = np.cos(
    2 * np.pi * (master["month"] - 1) / 12
)

days_in_year = np.where(
    master["date"].dt.is_leap_year,
    366,
    365
)

master["day_of_year_sin"] = np.sin(
    2 * np.pi
    * (master["day_of_year"] - 1)
    / days_in_year
)

master["day_of_year_cos"] = np.cos(
    2 * np.pi
    * (master["day_of_year"] - 1)
    / days_in_year
)


# ==========================================================
# 14. ENVIRONMENTAL DATA COMPLETENESS
# ==========================================================

environmental_features = (
    rainfall_features + soil_features
)

master["rainfall_available"] = (
    master["rainfall_mean_mm"]
    .notna()
    .astype(int)
)

master["soil_moisture_available"] = (
    master["soil_moisture_mean"]
    .notna()
    .astype(int)
)

master["environmental_data_available"] = (

    master["rainfall_available"].eq(1)

    & master["soil_moisture_available"].eq(1)

).astype(int)

master["feature_completeness"] = (

    master[environmental_features]
    .notna()
    .mean(axis=1)

)


# ==========================================================
# 15. EXTRACT POSITIVE FLOOD EVENTS
# ==========================================================

positive_events = master[
    master["flood_label"].eq(1)
].copy()

print("\nConfirmed flood observations:")

print(

    positive_events[[
        "date",
        "episode_id",
        "rainfall_mean_mm",
        "soil_moisture_mean",
        "flood_label"
    ]].to_string(index=False)

)


# ==========================================================
# 16. CHECK LABEL CONSISTENCY
# ==========================================================

positive_mask = master["flood_label"].eq(1)

inconsistent_positive = (

    positive_mask

    & ~master["provisional_label"]
      .eq(1)
      .fillna(False)

)

if inconsistent_positive.any():

    raise ValueError(
        "Confirmed positive labels do not "
        "match provisional positive labels."
    )


invalid_negative = (

    master["provisional_label"].eq(0)

    & master["excluded_period"]

)

if invalid_negative.any():

    raise ValueError(
        "Negative samples found inside "
        "excluded disaster periods."
    )


# ==========================================================
# 17. PREPARE DATASET SUBSETS
# ==========================================================

verified_dataset = master[
    master["flood_label"].notna()
].copy()

provisional_dataset = master[
    master["provisional_label"].notna()
].copy()

unknown_dataset = master[
    master["flood_label"].isna()
].copy()


# ==========================================================
# 18. GENERATE MISSING VALUE REPORT
# ==========================================================

missing_report = pd.DataFrame({

    "column": master.columns,

    "missing_count":
        master.isna().sum().values,

    "missing_percentage":
        master.isna().mean().values * 100,

    "available_count":
        master.notna().sum().values

})

missing_report = missing_report.sort_values(

    "missing_percentage",

    ascending=False

)


# ==========================================================
# 19. GENERATE YEARLY SUMMARY
# ==========================================================

yearly_summary = master.groupby(
    "year"
).agg(

    total_days=(
        "date",
        "count"
    ),

    valid_rainfall_days=(
        "rainfall_available",
        "sum"
    ),

    valid_soil_moisture_days=(
        "soil_moisture_available",
        "sum"
    ),

    valid_environmental_days=(
        "environmental_data_available",
        "sum"
    ),

    annual_mean_daily_rainfall_mm=(
        "rainfall_mean_mm",
        "mean"
    ),

    maximum_daily_mean_rainfall_mm=(
        "rainfall_mean_mm",
        "max"
    ),

    mean_soil_moisture=(
        "soil_moisture_mean",
        "mean"
    ),

    confirmed_flood_days=(
        "flood_label",
        lambda x: x.eq(1).sum()
    ),

    verified_non_event_days=(
        "flood_label",
        lambda x: x.eq(0).sum()
    ),

    provisional_negative_days=(
        "provisional_label",
        lambda x: x.eq(0).sum()
    )

).reset_index()


# ==========================================================
# 20. FINAL DATASET VALIDATION
# ==========================================================

master = master.sort_values(
    "date"
).reset_index(drop=True)

if master["date"].duplicated().any():

    raise ValueError(
        "Duplicate dates in master dataset."
    )

if len(master) != len(EXPECTED_DATES):

    raise ValueError(
        "Unexpected master dataset length."
    )

if not master["date"].diff().dropna().eq(
    pd.Timedelta(days=1)
).all():

    raise ValueError(
        "Non-continuous daily calendar."
    )


# ==========================================================
# 21. SAVE OUTPUT FILES
# ==========================================================

outputs = {

    "chamoli_historical_integrated.csv":
        master,

    "historical_verified_integrated.csv":
        verified_dataset,

    "historical_provisional_integrated.csv":
        provisional_dataset,

    "historical_unknown_labels.csv":
        unknown_dataset,

    "historical_positive_events.csv":
        positive_events,

    "historical_missing_value_report.csv":
        missing_report,

    "historical_yearly_summary.csv":
        yearly_summary

}

for filename, dataframe in outputs.items():

    path = OUTPUT_DIR / filename

    dataframe.to_csv(
        path,
        index=False
    )

    print(
        f"Saved {filename}: "
        f"{dataframe.shape}"
    )


# ==========================================================
# 22. DISPLAY FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 65)

print("HISTORICAL TEMPORAL INTEGRATION SUMMARY")

print("=" * 65)

print("\nDataset shape:", master.shape)

print("Start date:", master["date"].min())

print("End date:", master["date"].max())

print("\nTotal observations:", len(master))

print(
    "Valid rainfall days:",
    master["rainfall_available"].sum()
)

print(
    "Valid soil moisture days:",
    master["soil_moisture_available"].sum()
)

print(
    "Days with both measurements:",
    master["environmental_data_available"].sum()
)

print(
    "Confirmed flood days:",
    master["flood_label"].eq(1).sum()
)

print("\nVerified label distribution:")

print(
    master["flood_label"]
    .value_counts(dropna=False)
)

print("\nProvisional label distribution:")

print(
    master["provisional_label"]
    .value_counts(dropna=False)
)

print("\nYearly summary:")

print(
    yearly_summary.to_string(index=False)
)

print("\nMissing value report:")

print(
    missing_report.to_string(index=False)
)

if provisional_dataset[
    "provisional_label"
].nunique() < 2:

    print(
        "\nWARNING: Experimental dataset "
        "does not contain both classes."
    )

print("\nOutput directory:", OUTPUT_DIR)

print("\nHistorical temporal integration completed.")
