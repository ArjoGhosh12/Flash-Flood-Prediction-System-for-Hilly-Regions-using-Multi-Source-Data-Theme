
import pandas as pd
from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data/raw/flood_history"
    / "chamoli_flood_inventory.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/flood_verification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2015-04-01")
END_DATE = pd.Timestamp("2023-12-31")

TARGET_HAZARDS = [
    "flash_flood",
    "cloudburst_flash_flood"
]

REVIEW_HAZARDS = [
    "heavy_rain_flood"
]


# ==========================================================
# 2. LOAD HISTORICAL INVENTORY
# ==========================================================

events = pd.read_csv(INPUT_PATH)

events["event_start_date"] = pd.to_datetime(
    events["event_start_date"],
    errors="coerce"
)

events["event_end_date"] = pd.to_datetime(
    events["event_end_date"],
    errors="coerce"
)

events["event_end_date"] = (
    events["event_end_date"]
    .fillna(events["event_start_date"])
)

events["primary_hazard"] = (
    events["primary_hazard"]
    .astype("string")
    .str.strip()
    .str.lower()
)

if events["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs detected.")

invalid_dates = events[
    events["event_start_date"].isna()
    | (
        events["event_end_date"]
        < events["event_start_date"]
    )
]

if not invalid_dates.empty:

    invalid_dates.to_csv(
        OUTPUT_DIR / "invalid_events.csv",
        index=False
    )

    raise ValueError(
        "Invalid event dates detected."
    )

print("Total historical events:", len(events))


# ==========================================================
# 3. FILTER TRAINING PERIOD
# ==========================================================

historical = events[
    events["event_start_date"].between(
        START_DATE,
        END_DATE
    )
].copy()

print(
    "Events within training period:",
    len(historical)
)


# ==========================================================
# 4. CLASSIFY HISTORICAL EVENTS
# ==========================================================

historical["review_category"] = "separate_hazard"

historical.loc[
    historical["primary_hazard"].isin(
        TARGET_HAZARDS
    ),
    "review_category"
] = "flash_flood_candidate"

historical.loc[
    historical["primary_hazard"].isin(
        REVIEW_HAZARDS
    ),
    "review_category"
] = "manual_review"


# ==========================================================
# 5. PREPARE MANUAL VERIFICATION SHEET
# ==========================================================

review = historical[
    historical["review_category"].isin([
        "flash_flood_candidate",
        "manual_review"
    ])
].copy()

review["review_decision"] = "pending"

review["verified_source_url"] = ""

review["verified_event_date"] = ""

review["verified_location"] = ""

review["verified_hazard_type"] = ""

review["verification_evidence"] = ""

review["episode_id"] = ""

review["reviewer_notes"] = ""

review_columns = [

    "event_id",
    "event_start_date",
    "event_end_date",
    "primary_hazard",
    "event_description",
    "affected_village",
    "source_name",
    "source_url",
    "review_category",
    "review_decision",
    "verified_source_url",
    "verified_event_date",
    "verified_location",
    "verified_hazard_type",
    "verification_evidence",
    "episode_id",
    "reviewer_notes"

]

review = review[review_columns]

review_path = (
    OUTPUT_DIR
    / "historical_events_review.csv"
)

# Prevent overwriting completed manual reviews.

if not review_path.exists():

    review.to_csv(
        review_path,
        index=False
    )

else:

    print(
        "Existing review sheet preserved."
    )


# ==========================================================
# 6. EXPORT SEPARATE HAZARDS
# ==========================================================

separate = historical[
    historical["review_category"]
    == "separate_hazard"
]

separate.to_csv(
    OUTPUT_DIR / "separate_hazards.csv",
    index=False
)

historical.to_csv(
    OUTPUT_DIR / "historical_events_in_period.csv",
    index=False
)


# ==========================================================
# 7. CREATE NON-EVENT REVIEW TEMPLATE
# ==========================================================

negative_path = (
    OUTPUT_DIR
    / "verified_non_event_days.csv"
)

if not negative_path.exists():

    pd.DataFrame(columns=[

        "date",
        "district",
        "review_decision",
        "source_url",
        "evidence_summary"

    ]).to_csv(
        negative_path,
        index=False
    )


# ==========================================================
# 8. DISPLAY SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("HISTORICAL FLOOD VERIFICATION")
print("=" * 60)

print("\nHazard distribution:")

print(
    historical["primary_hazard"]
    .value_counts()
)

print("\nReview category distribution:")

print(
    historical["review_category"]
    .value_counts()
)

print("\nEvents requiring manual review:")

print(
    review[[
        "event_id",
        "event_start_date",
        "primary_hazard",
        "review_category"
    ]].to_string(index=False)
)

print("\nReview sheet:", review_path)

print("\nVerification preparation completed.")
