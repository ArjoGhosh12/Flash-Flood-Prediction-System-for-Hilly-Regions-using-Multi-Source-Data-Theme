
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VERIFICATION_DIR = (
    BASE_DIR
    / "data/processed/flood_verification"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/integrated/historical"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2015-04-01"
END_DATE = "2023-12-31"

EXCLUSION_BUFFER_DAYS = 7

TARGET_HAZARDS = [
    "flash_flood",
    "cloudburst_flash_flood"
]


# ==========================================================
# 2. CREATE DAILY LABEL DATAFRAME
# ==========================================================

labels = pd.DataFrame({

    "date": pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

})

labels["district"] = "Chamoli"

labels["flood_label"] = pd.Series(
    pd.NA,
    index=labels.index,
    dtype="Int64"
)

labels["provisional_label"] = pd.Series(
    pd.NA,
    index=labels.index,
    dtype="Int64"
)

labels["label_status"] = "unknown"

labels["episode_id"] = ""

labels["excluded_period"] = False


# ==========================================================
# 3. LOAD REVIEWED EVENTS
# ==========================================================

events = pd.read_csv(
    VERIFICATION_DIR
    / "historical_events_review.csv"
)

all_events = pd.read_csv(
    VERIFICATION_DIR
    / "historical_events_in_period.csv"
)

events["review_decision"] = (
    events["review_decision"]
    .astype("string")
    .str.strip()
    .str.lower()
)

events["verified_event_date"] = pd.to_datetime(
    events["verified_event_date"],
    errors="coerce"
)


# ==========================================================
# 4. EXCLUDE REPORTED DISASTER PERIODS
# ==========================================================

def exclude_period(start, end):

    start = pd.to_datetime(start, errors="coerce")
    end = pd.to_datetime(end, errors="coerce")

    if pd.isna(start):
        return

    if pd.isna(end):
        end = start

    start -= pd.Timedelta(
        days=EXCLUSION_BUFFER_DAYS
    )

    end += pd.Timedelta(
        days=EXCLUSION_BUFFER_DAYS
    )

    mask = labels["date"].between(start, end)

    labels.loc[
        mask,
        "excluded_period"
    ] = True


for _, event in all_events.iterrows():

    exclude_period(
        event["event_start_date"],
        event["event_end_date"]
    )


# Also exclude unresolved multi-district reports.

multi_path = (
    BASE_DIR
    / "data/raw/flood_history"
    / "chamoli_multidistrict_review.csv"
)

if multi_path.exists():

    multi = pd.read_csv(multi_path)

    for _, event in multi.iterrows():

        start = pd.to_datetime(
            event["Start Date"],
            dayfirst=True,
            errors="coerce"
        )

        end = pd.to_datetime(
            event["End Date"],
            dayfirst=True,
            errors="coerce"
        )

        exclude_period(start, end)


# ==========================================================
# 5. VALIDATE CONFIRMED POSITIVE EVENTS
# ==========================================================

confirmed = events[
    events["review_decision"].eq("confirmed")
].copy()

required_fields = [

    "verified_source_url",
    "verified_location",
    "verification_evidence",
    "episode_id"

]

for column in required_fields:

    invalid = (
        confirmed[column].isna()
        | confirmed[column]
          .astype(str)
          .str.strip()
          .eq("")
    )

    if invalid.any():

        raise ValueError(
            f"Confirmed event missing {column}"
        )

if confirmed["verified_event_date"].isna().any():

    raise ValueError(
        "Confirmed event has invalid date."
    )

if not confirmed["verified_hazard_type"].isin(
    TARGET_HAZARDS
).all():

    raise ValueError(
        "Unsupported confirmed hazard type."
    )

# Exclude periods around corrected event dates.

for date in confirmed["verified_event_date"]:

    exclude_period(date, date)

# Use earliest verified onset per disaster episode.

confirmed = (
    confirmed
    .sort_values("verified_event_date")
    .drop_duplicates("episode_id")
)


# ==========================================================
# 6. ASSIGN POSITIVE LABELS
# ==========================================================

for _, event in confirmed.iterrows():

    event_date = event[
        "verified_event_date"
    ].normalize()

    mask = labels["date"].eq(event_date)

    labels.loc[mask, "flood_label"] = 1

    labels.loc[mask, "provisional_label"] = 1

    labels.loc[
        mask,
        "label_status"
    ] = "confirmed_flash_flood"

    labels.loc[
        mask,
        "episode_id"
    ] = event["episode_id"]


# ==========================================================
# 7. LOAD VERIFIED NON-EVENT DAYS
# ==========================================================

negative = pd.read_csv(

    VERIFICATION_DIR
    / "verified_non_event_days.csv"

)

negative["date"] = pd.to_datetime(
    negative["date"],
    errors="coerce"
)

negative = negative[

    negative["review_decision"]
    .eq("confirmed")

    & negative["district"].eq("Chamoli")

    & negative["source_url"].fillna("")
    .str.strip().ne("")

    & negative["evidence_summary"].fillna("")
    .str.strip().ne("")

]

negative_mask = (

    labels["date"].isin(negative["date"])

    & ~labels["excluded_period"]

    & labels["flood_label"].isna()

)

labels.loc[
    negative_mask,
    "flood_label"
] = 0

labels.loc[
    negative_mask,
    "provisional_label"
] = 0

labels.loc[
    negative_mask,
    "label_status"
] = "verified_non_event"


# ==========================================================
# 8. CREATE PROVISIONAL NON-EVENT LABELS
# ==========================================================

# These are assumed non-events, not verified negatives.
# They are kept separate from the strict training dataset.

provisional_mask = (

    ~labels["excluded_period"]

    & labels["flood_label"].isna()

)

labels.loc[
    provisional_mask,
    "provisional_label"
] = 0

labels.loc[
    provisional_mask,
    "label_status"
] = "assumed_non_event"


# ==========================================================
# 9. GENERATE OUTPUT DATASETS
# ==========================================================

verified_dataset = labels[
    labels["flood_label"].notna()
].copy()

provisional_dataset = labels[
    labels["provisional_label"].notna()
].copy()

labels.to_csv(

    OUTPUT_DIR
    / "chamoli_historical_labels.csv",

    index=False

)

verified_dataset.to_csv(

    OUTPUT_DIR
    / "verified_historical_labels.csv",

    index=False

)

provisional_dataset.to_csv(

    OUTPUT_DIR
    / "provisional_historical_labels.csv",

    index=False

)


# ==========================================================
# 10. DISPLAY LABEL DISTRIBUTION
# ==========================================================

print("\n" + "=" * 60)
print("HISTORICAL LABEL GENERATION")
print("=" * 60)

print("Total calendar days:", len(labels))

print("\nVerified label distribution:")

print(
    labels["flood_label"]
    .value_counts(dropna=False)
)

print("\nProvisional label distribution:")

print(
    labels["provisional_label"]
    .value_counts(dropna=False)
)

print("\nLabel status distribution:")

print(
    labels["label_status"].value_counts()
)

print(
    "\nExcluded days:",
    labels["excluded_period"].sum()
)

print(
    "Verified flood episodes:",
    confirmed["episode_id"].nunique()
)

print(
    "Verified training samples:",
    len(verified_dataset)
)

print(
    "Provisional training samples:",
    len(provisional_dataset)
)

if verified_dataset["flood_label"].nunique() < 2:

    print(
        "\nWARNING: Verified dataset does not "
        "contain both classes."
    )

    print(
        "Supervised training is not ready."
    )

print("\nHistorical label generation completed.")
