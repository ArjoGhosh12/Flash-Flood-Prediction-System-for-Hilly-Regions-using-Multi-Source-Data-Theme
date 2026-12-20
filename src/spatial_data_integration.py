import numpy as np
import pandas as pd
from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VILLAGE_PATH = (
    BASE_DIR
    / "data/processed/features/chamoli_village_features.csv"
)

TEMPORAL_PATH = (
    BASE_DIR
    / "data/integrated/chamoli_labelled_daily.csv"
)

MANIFEST_PATH = (
    BASE_DIR
    / "data/integrated/feature_manifest.csv"
)

OUTPUT_DIR = BASE_DIR / "data/integrated/spatial"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPORT_LAST_N_DAYS = 30


# ==========================================================
# 2. LOAD DATASETS
# ==========================================================

villages = pd.read_csv(
    VILLAGE_PATH,
    dtype={"village_lgd_code": "string"}
)

temporal = pd.read_csv(TEMPORAL_PATH)

manifest = pd.read_csv(MANIFEST_PATH)

temporal["date"] = pd.to_datetime(
    temporal["date"]
)

temporal = temporal.sort_values("date")

print("Village records:", len(villages))
print("Temporal observations:", len(temporal))


# ==========================================================
# 3. HANDLE DUPLICATE VILLAGE IDENTIFIERS
# ==========================================================

villages["village_lgd_code"] = (
    villages["village_lgd_code"]
    .str.strip()
)

duplicate_mask = villages[
    "village_lgd_code"
].duplicated(keep=False)

duplicates = villages.loc[duplicate_mask].copy()

duplicates.to_csv(
    OUTPUT_DIR / "duplicate_village_records.csv",
    index=False
)

print(
    "Records with duplicate LGD codes:",
    duplicate_mask.sum()
)

# Preserve original LGD codes.
# Assign unique internal identifiers to spatial records.

villages["spatial_unit_id"] = [
    f"CHAMOLI_{i:05d}"
    for i in range(1, len(villages) + 1)
]

print(
    "Unique spatial units:",
    villages["spatial_unit_id"].nunique()
)


# ==========================================================
# 4. SELECT STATIC FEATURES
# ==========================================================

static_prefixes = (
    "elevation_",
    "slope_",
    "aspect_",
    "twi_",
    "flow_accumulation_",
    "distance_to_stream_",
    "area_within_",
    "stream_"
)

static_features = [
    column
    for column in villages.columns
    if column.startswith(static_prefixes)
]

# Aspect is circular, so retain northness and eastness
# instead of the raw mean angle.

static_features = [
    column
    for column in static_features
    if column != "aspect_mean_degrees"
]

for column in static_features:

    villages[column] = pd.to_numeric(
        villages[column],
        errors="coerce"
    )

villages[static_features] = (
    villages[static_features]
    .replace([np.inf, -np.inf], np.nan)
)

villages["static_feature_completeness"] = (
    villages[static_features]
    .notna()
    .mean(axis=1)
)


# ==========================================================
# 5. SELECT DYNAMIC FEATURES
# ==========================================================

dynamic_features = (
    manifest.loc[
        manifest["role"].eq("predictor"),
        "feature"
    ]
    .drop_duplicates()
    .tolist()
)

missing = set(dynamic_features) - set(temporal.columns)

if missing:
    raise ValueError(f"Missing predictors: {missing}")

dynamic = temporal[
    [
        "date",
        "observation_cutoff_date"
    ] + dynamic_features
].copy()

if EXPORT_LAST_N_DAYS is not None:

    dynamic = dynamic.tail(EXPORT_LAST_N_DAYS)


# ==========================================================
# 6. PREPARE STATIC DATASET
# ==========================================================

metadata_columns = [
    "spatial_unit_id",
    "village_lgd_code",
    "village_name",
    "district",
    "village_area_km2"
]

static = villages[
    metadata_columns
    + static_features
    + ["static_feature_completeness"]
].copy()

static.to_csv(
    OUTPUT_DIR / "chamoli_static_features.csv",
    index=False
)

pd.DataFrame({
    "feature": static_features,
    "role": "static_predictor"
}).to_csv(
    OUTPUT_DIR / "static_feature_manifest.csv",
    index=False
)


# ==========================================================
# 7. SPATIOTEMPORAL INTEGRATION
# ==========================================================

output_path = (
    OUTPUT_DIR
    / "chamoli_spatiotemporal_features.csv"
)

total_rows = 0
first_batch = True

for period, batch in dynamic.groupby(
    dynamic["date"].dt.to_period("M")
):

    combined = static.merge(
        batch,
        how="cross"
    )

    combined["village_flood_label"] = pd.Series(
        pd.NA,
        index=combined.index,
        dtype="Int64"
    )

    combined["environmental_spatial_scale"] = (
        "district"
    )

    combined.to_csv(
        output_path,
        mode="w" if first_batch else "a",
        header=first_batch,
        index=False
    )

    total_rows += len(combined)
    first_batch = False

    print(
        f"Processed {period}: "
        f"{len(combined)} records"
    )


# ==========================================================
# 8. SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("SPATIAL INTEGRATION SUMMARY")
print("=" * 60)

print("Spatial units:", len(static))
print("Static predictors:", len(static_features))
print("Dynamic predictors:", len(dynamic_features))
print("Temporal observations:", len(dynamic))
print("Spatiotemporal records:", total_rows)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSpatial integration completed successfully.")