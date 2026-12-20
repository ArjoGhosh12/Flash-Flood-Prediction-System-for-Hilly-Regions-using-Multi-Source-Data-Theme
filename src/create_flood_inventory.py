
from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "data/raw/flood_history"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "chamoli_flood_inventory.csv"


# ---------------------------------------------------------
# 2. INVENTORY SCHEMA
# ---------------------------------------------------------

COLUMNS = [
    "event_id",
    "event_start_date",
    "event_end_date",
    "primary_hazard",
    "event_description",
    "affected_village",
    "village_lgd_code",
    "river_name",
    "latitude",
    "longitude",
    "location_precision",
    "severity",
    "source_name",
    "source_url",
    "source_publication_date",
    "evidence_summary",
    "confidence",
    "verification_status",
]


# ---------------------------------------------------------
# 3. ALLOWED VALUES
# ---------------------------------------------------------

ALLOWED_HAZARDS = {
    "flash_flood",
    "riverine_flood",
    "glacial_lake_outburst_flood",
    "debris_flow",
    "cloudburst",
    "landslide",
    "other",
}

ALLOWED_SEVERITIES = {
    "low",
    "moderate",
    "high",
    "very_high",
    "unknown",
}

ALLOWED_PRECISIONS = {
    "village",
    "river",
    "watershed",
    "district",
    "approximate",
    "unknown",
}

ALLOWED_CONFIDENCE = {
    "high",
    "medium",
    "low",
}

ALLOWED_STATUSES = {
    "confirmed",
    "probable",
    "unverified",
}


# ---------------------------------------------------------
# 4. CREATE EMPTY INVENTORY TEMPLATE
# ---------------------------------------------------------

def create_template():

    if OUTPUT_FILE.exists():

        print("Inventory file already exists.")
        print("Existing data will NOT be overwritten.")

        return

    df = pd.DataFrame(columns=COLUMNS)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print("Flood inventory template created:")
    print(OUTPUT_FILE)


# ---------------------------------------------------------
# 5. VALIDATE INVENTORY
# ---------------------------------------------------------

def validate_inventory():

    if not OUTPUT_FILE.exists():

        raise FileNotFoundError(
            "Inventory file does not exist."
        )

    df = pd.read_csv(OUTPUT_FILE)

    errors = []

    # Check required columns.
    missing_columns = [
        col for col in COLUMNS
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:

        print("\nInventory currently contains no events.")
        print("Add documented events before validation.")

        return

    # Check duplicate event IDs.
    if df["event_id"].duplicated().any():

        errors.append("Duplicate event IDs detected.")

    # Check required information.
    required_fields = [
        "event_id",
        "event_start_date",
        "primary_hazard",
        "event_description",
        "source_name",
        "source_url",
        "evidence_summary",
        "confidence",
        "verification_status",
    ]

    for field in required_fields:

        missing = df[field].isna() | (
            df[field].astype(str).str.strip() == ""
        )

        if missing.any():

            errors.append(
                f"{field}: {missing.sum()} missing values."
            )

    # Validate dates.
    start_dates = pd.to_datetime(
        df["event_start_date"],
        errors="coerce"
    )

    end_dates = pd.to_datetime(
        df["event_end_date"],
        errors="coerce"
    )

    if start_dates.isna().any():

        errors.append("Invalid event start dates.")

    valid_end = end_dates.notna() & start_dates.notna()

    if (end_dates[valid_end] < start_dates[valid_end]).any():

        errors.append(
            "Some event end dates precede their start dates."
        )

    # Validate classifications.
    def check_allowed(column, allowed):

        values = set(
            df[column]
            .dropna()
            .astype(str)
            .str.lower()
        )

        invalid = values - allowed

        if invalid:

            errors.append(
                f"{column}: invalid values {invalid}"
            )

    check_allowed("primary_hazard", ALLOWED_HAZARDS)
    check_allowed("severity", ALLOWED_SEVERITIES)
    check_allowed("location_precision", ALLOWED_PRECISIONS)
    check_allowed("confidence", ALLOWED_CONFIDENCE)
    check_allowed("verification_status", ALLOWED_STATUSES)

    # Validate coordinates when supplied.
    latitude = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    longitude = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    coordinate_present = (
        df["latitude"].notna()
        | df["longitude"].notna()
    )

    coordinate_invalid = (
        coordinate_present
        & (
            latitude.isna()
            | longitude.isna()
            | ~latitude.between(-90, 90)
            | ~longitude.between(-180, 180)
        )
    )

    if coordinate_invalid.any():

        errors.append(
            "Invalid or incomplete latitude/longitude values."
        )

    # Check village LGD codes against the official boundary file.
    boundary_file = (
        ROOT
        / "data/processed/boundaries/chamoli_villages_utm44.gpkg"
    )

    if boundary_file.exists():

        import geopandas as gpd

        villages = gpd.read_file(boundary_file)

        valid_codes = set(
            villages["Vill_LGD"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        supplied_codes = (
            df["village_lgd_code"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        invalid_codes = set(supplied_codes) - valid_codes

        if invalid_codes:

            errors.append(
                f"Village LGD codes not found in Chamoli boundaries: "
                f"{invalid_codes}"
            )

    # Final report.
    print("\n================================")
    print("FLOOD INVENTORY VALIDATION")
    print("================================")

    print("Total events:", len(df))

    if errors:

        print("\nValidation errors:")

        for error in errors:

            print("-", error)

        raise ValueError(
            "Please correct the inventory errors."
        )

    print("\nAll validation checks passed.")


# ---------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    create_template()

    print("\nTo validate after adding event records, run:")
    print(
        "python src/create_flood_inventory.py --validate"
    )

    import sys

    if "--validate" in sys.argv:

        validate_inventory()
