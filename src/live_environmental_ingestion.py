
import os
import ee
import json
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

PROJECT_ID = os.getenv("GEE_PROJECT_ID")

OUTPUT_DIR = BASE_DIR / "data/raw/live"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK_DAYS = 60

TODAY = datetime.now(timezone.utc).date()

START_DATE = TODAY - timedelta(days=LOOKBACK_DAYS)

END_DATE = TODAY

if not PROJECT_ID:
    raise ValueError("Missing GEE_PROJECT_ID.")

ee.Initialize(project=PROJECT_ID)

print("Earth Engine initialized.")

print("Start date:", START_DATE)
print("End date (exclusive):", END_DATE)


# ==========================================================
# 2. CHAMOLI BOUNDARY
# ==========================================================

districts = ee.FeatureCollection(
    "FAO/GAUL/2015/level2"
)

chamoli = districts.filter(
    ee.Filter.And(
        ee.Filter.eq("ADM0_NAME", "India"),
        ee.Filter.eq("ADM2_NAME", "Chamoli")
    )
)

if chamoli.size().getInfo() == 0:
    raise ValueError("Chamoli boundary unavailable.")

region = chamoli.geometry()


# ==========================================================
# 3. ENVIRONMENTAL COLLECTIONS
# ==========================================================

rainfall_collection = (
    ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
    .filterBounds(region)
    .filterDate(str(START_DATE), str(END_DATE))
    .select("precipitation")
)

soil_collection = (
    ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    .filterBounds(region)
    .filterDate(str(START_DATE), str(END_DATE))
    .select("volumetric_soil_water_layer_1")
)


# ==========================================================
# 4. REDUCERS
# ==========================================================

rain_reducer = (
    ee.Reducer.mean()
    .combine(
        reducer2=ee.Reducer.max(),
        sharedInputs=True
    )
    .combine(
        reducer2=ee.Reducer.count(),
        sharedInputs=True
    )
)

soil_reducer = (
    ee.Reducer.mean()
    .combine(
        reducer2=ee.Reducer.median(),
        sharedInputs=True
    )
    .combine(
        reducer2=ee.Reducer.minMax(),
        sharedInputs=True
    )
    .combine(
        reducer2=ee.Reducer.stdDev(),
        sharedInputs=True
    )
    .combine(
        reducer2=ee.Reducer.count(),
        sharedInputs=True
    )
)


# ==========================================================
# 5. DAILY RAINFALL EXTRACTION
# ==========================================================

def extract_rainfall(date):

    date = ee.Date(date)

    daily = rainfall_collection.filterDate(
        date,
        date.advance(1, "day")
    )

    image_count = daily.size()

    empty = (
        ee.Image.constant(0)
        .rename("rainfall")
        .updateMask(ee.Image.constant(0))
    )

    accumulated = (
        daily.sum()
        .multiply(0.5)
        .rename("rainfall")
        .updateMask(daily.count().eq(48))
    )

    image = ee.Image(
        ee.Algorithms.If(
            image_count.eq(48),
            accumulated,
            empty
        )
    )

    stats = image.reduceRegion(
        reducer=rain_reducer,
        geometry=region,
        scale=11000,
        crs="EPSG:4326",
        maxPixels=1e9,
        tileScale=4
    )

    return ee.Feature(None, stats).set({
        "date": date.format("YYYY-MM-dd"),
        "rainfall_image_count": image_count,
        "rainfall_product_status":
            daily.aggregate_array("status").distinct()
    })


# ==========================================================
# 6. DAILY SOIL MOISTURE EXTRACTION
# ==========================================================

def extract_soil_moisture(date):

    date = ee.Date(date)

    daily = soil_collection.filterDate(
        date,
        date.advance(1, "day")
    )

    image_count = daily.size()

    empty = (
        ee.Image.constant(0)
        .rename("soil_moisture")
        .updateMask(ee.Image.constant(0))
    )

    image = ee.Image(
        ee.Algorithms.If(
            image_count.gt(0),
            daily.mean().rename("soil_moisture"),
            empty
        )
    )

    image = image.updateMask(
        image.gte(0).And(image.lte(1))
    )

    stats = image.reduceRegion(
        reducer=soil_reducer,
        geometry=region,
        scale=11132,
        crs="EPSG:4326",
        maxPixels=1e9,
        tileScale=4
    )

    return ee.Feature(None, stats).set({
        "date": date.format("YYYY-MM-dd"),
        "soil_moisture_image_count": image_count
    })


# ==========================================================
# 7. RETRIEVE DATA IN SMALL BATCHES
# ==========================================================

def fetch_collection(extractor):

    records = []

    batch_size = 7

    for offset in range(
        0, LOOKBACK_DAYS, batch_size
    ):

        batch_start = START_DATE + timedelta(
            days=offset
        )

        days = min(
            batch_size,
            LOOKBACK_DAYS - offset
        )

        dates = ee.List.sequence(
            0, days - 1
        ).map(
            lambda day: ee.Date(
                str(batch_start)
            ).advance(day, "day")
        )

        collection = ee.FeatureCollection(
            dates.map(extractor)
        )

        response = collection.getInfo()

        records.extend([
            feature["properties"]
            for feature in response["features"]
        ])

        print(
            f"Retrieved {batch_start}: "
            f"{days} days"
        )

    return pd.DataFrame(records)


print("\nRetrieving rainfall...")

rainfall = fetch_collection(extract_rainfall)

print("\nRetrieving soil moisture...")

soil = fetch_collection(extract_soil_moisture)


# ==========================================================
# 8. STANDARDIZE COLUMN NAMES
# ==========================================================

rainfall = rainfall.rename(columns={
    "rainfall_mean": "rainfall_mean_mm",
    "rainfall_max": "rainfall_max_mm",
    "rainfall_count": "rainfall_valid_pixel_count"
})

soil = soil.rename(columns={
    "soil_moisture_count":
        "soil_moisture_valid_pixel_count",

    "soil_moisture_stdDev":
        "soil_moisture_std"
})

for column in [
    "rainfall_mean_mm",
    "rainfall_max_mm",
    "rainfall_valid_pixel_count"
]:
    if column not in rainfall.columns:
        rainfall[column] = float("nan")

for column in [
    "soil_moisture_mean",
    "soil_moisture_median",
    "soil_moisture_min",
    "soil_moisture_max",
    "soil_moisture_std",
    "soil_moisture_valid_pixel_count"
]:
    if column not in soil.columns:
        soil[column] = float("nan")


# ==========================================================
# 9. SAVE DATASETS
# ==========================================================

rainfall = rainfall.sort_values("date")

soil = soil.sort_values("date")

rainfall.to_csv(
    OUTPUT_DIR / "live_rainfall.csv",
    index=False
)

soil.to_csv(
    OUTPUT_DIR / "live_soil_moisture.csv",
    index=False
)


# ==========================================================
# 10. GENERATE INGESTION METADATA
# ==========================================================

valid_rain = rainfall.loc[
    rainfall["rainfall_mean_mm"].notna()
]

valid_soil = soil.loc[
    soil["soil_moisture_mean"].notna()
]

metadata = {
    "district": "Chamoli",

    "retrieved_at_utc":
        datetime.now(timezone.utc).isoformat(),

    "start_date": str(START_DATE),

    "end_date_exclusive": str(END_DATE),

    "rainfall_source": "GPM IMERG V07",

    "soil_moisture_source": "ERA5-Land",

    "valid_rainfall_days": len(valid_rain),

    "valid_soil_moisture_days": len(valid_soil),

    "latest_rainfall_date": (
        valid_rain["date"].max()
        if not valid_rain.empty else None
    ),

    "latest_soil_moisture_date": (
        valid_soil["date"].max()
        if not valid_soil.empty else None
    )
}

with open(
    OUTPUT_DIR / "ingestion_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

print("\nINGESTION SUMMARY")

print(json.dumps(metadata, indent=4))

print("\nEnvironmental data retrieval completed.")
