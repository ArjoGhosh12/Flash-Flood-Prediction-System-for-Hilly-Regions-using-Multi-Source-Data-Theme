import pandas as pd
from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data/raw/flood_history/chamoli_flood_inventory.csv"
)

MULTIDISTRICT_PATH = (
    BASE_DIR
    / "data/raw/flood_history/chamoli_multidistrict_review.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed/flood_history"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. LOAD HISTORICAL FLOOD DATA
# ==========================================================

df = pd.read_csv(INPUT_PATH)

print("\nOriginal dataset shape:", df.shape)

required_columns = [
    "event_id",
    "event_start_date",
    "event_end_date",
    "primary_hazard",
    "verification_status"
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")


# ==========================================================
# 3. DATE PREPROCESSING
# ==========================================================

df["event_start_date"] = pd.to_datetime(
    df["event_start_date"],
    errors="coerce"
)

df["event_end_date"] = pd.to_datetime(
    df["event_end_date"],
    errors="coerce"
)

invalid_dates = (
    df["event_start_date"].isna()
    | df["event_end_date"].isna()
    | (df["event_end_date"] < df["event_start_date"])
)

df.loc[invalid_dates].to_csv(
    OUTPUT_DIR / "invalid_date_records.csv",
    index=False
)

df = df.loc[~invalid_dates].copy()


# ==========================================================
# 4. REMOVE EXACT DUPLICATES
# ==========================================================

df = df.drop_duplicates()

if df["event_id"].duplicated().any():
    raise ValueError(
        "Repeated event IDs require manual review."
    )


# ==========================================================
# 5. TEMPORAL FEATURE EXTRACTION
# ==========================================================

df["year"] = df["event_start_date"].dt.year
df["month"] = df["event_start_date"].dt.month
df["day"] = df["event_start_date"].dt.day

df["day_of_year"] = (
    df["event_start_date"].dt.dayofyear
)

df["duration_days"] = (
    df["event_end_date"] - df["event_start_date"]
).dt.days + 1


def get_season(month):

    if month in [12, 1, 2]:
        return "winter"

    elif month in [3, 4, 5]:
        return "pre_monsoon"

    elif month in [6, 7, 8, 9]:
        return "monsoon"

    else:
        return "post_monsoon"


df["season"] = df["month"].apply(get_season)


# ==========================================================
# 6. NORMALISE HAZARD CLASSIFICATION
# ==========================================================

df["primary_hazard"] = (
    df["primary_hazard"]
    .astype("string")
    .str.strip()
    .str.lower()
)

candidate_hazards = [
    "flash_flood",
    "cloudburst_flash_flood"
]

df["label_status"] = "manual_review"

df.loc[
    df["primary_hazard"].isin(candidate_hazards),
    "label_status"
] = "positive_candidate"

df.loc[
    df["primary_hazard"].isin([
        "landslide",
        "glacial_flood"
    ]),
    "label_status"
] = "separate_hazard"


# ==========================================================
# 7. PREPARE TARGET LABEL COLUMN
# ==========================================================

# Unverified events must not automatically become
# confirmed positive or negative training samples.

df["flood_label"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="Int64"
)

confirmed_positive = (
    df["label_status"].eq("positive_candidate")
    & df["verification_status"].eq("confirmed")
)

df.loc[confirmed_positive, "flood_label"] = 1


# ==========================================================
# 8. GEOGRAPHICAL PRECISION
# ==========================================================

df["spatially_located"] = (
    df["latitude"].notna()
    & df["longitude"].notna()
)

df["village_identified"] = (
    df["village_lgd_code"].notna()
)


# ==========================================================
# 9. SEPARATE RECORDS
# ==========================================================

flash_flood_candidates = df[
    df["label_status"] == "positive_candidate"
].copy()

manual_review = df[
    df["label_status"] == "manual_review"
].copy()

separate_hazards = df[
    df["label_status"] == "separate_hazard"
].copy()

verified_events = df[
    df["flood_label"].eq(1).fillna(False)
].copy()


# ==========================================================
# 10. MULTIDISTRICT RECORDS
# ==========================================================

multidistrict = pd.read_csv(MULTIDISTRICT_PATH)

multidistrict["Start Date"] = pd.to_datetime(
    multidistrict["Start Date"],
    format="%d-%m-%Y %H:%M",
    errors="coerce"
)

multidistrict["End Date"] = pd.to_datetime(
    multidistrict["End Date"],
    format="%d-%m-%Y %H:%M",
    errors="coerce"
)

multidistrict["label_status"] = (
    "requires_chamoli_specific_verification"
)


# ==========================================================
# 11. SAVE PROCESSED DATASETS
# ==========================================================

df.to_csv(
    OUTPUT_DIR / "processed_flood_inventory.csv",
    index=False
)

flash_flood_candidates.to_csv(
    OUTPUT_DIR / "flash_flood_candidates.csv",
    index=False
)

manual_review.to_csv(
    OUTPUT_DIR / "manual_review_events.csv",
    index=False
)

separate_hazards.to_csv(
    OUTPUT_DIR / "separate_hazard_events.csv",
    index=False
)

verified_events.to_csv(
    OUTPUT_DIR / "verified_flash_flood_events.csv",
    index=False
)

multidistrict.to_csv(
    OUTPUT_DIR / "multidistrict_pending_review.csv",
    index=False
)


# ==========================================================
# 12. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("HISTORICAL FLOOD PREPROCESSING SUMMARY")
print("=" * 60)

print("Total valid records:", len(df))

print(
    "Flash flood candidates:",
    len(flash_flood_candidates)
)

print("Manual review events:", len(manual_review))

print("Separate hazard events:", len(separate_hazards))

print("Verified flash floods:", len(verified_events))

print("Multidistrict records:", len(multidistrict))

print(
    "Spatially located events:",
    df["spatially_located"].sum()
)

print("\nHazard distribution:")
print(df["primary_hazard"].value_counts())

print("\nSeasonal distribution:")
print(df["season"].value_counts())

print("\nFiles saved to:", OUTPUT_DIR)

print("\nPreprocessing completed successfully.")