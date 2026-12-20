
import os
import ee

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

PROJECT_ID = os.getenv("GEE_PROJECT_ID")

if not PROJECT_ID:
    raise ValueError("GEE_PROJECT_ID is missing.")

ee.Initialize(project=PROJECT_ID)

print("Earth Engine connected successfully.")

districts = ee.FeatureCollection(
    "FAO/GAUL/2015/level2"
)

chamoli = districts.filter(
    ee.Filter.And(
        ee.Filter.eq("ADM0_NAME", "India"),
        ee.Filter.eq("ADM2_NAME", "Chamoli")
    )
)

count = chamoli.size().getInfo()

print("Chamoli boundary count:", count)

if count == 0:
    raise ValueError("Chamoli boundary not found.")

rainfall = ee.ImageCollection(
    "NASA/GPM_L3/IMERG_V07"
)

soil_moisture = ee.ImageCollection(
    "ECMWF/ERA5_LAND/DAILY_AGGR"
)

for name, collection in [
    ("GPM IMERG", rainfall),
    ("ERA5-Land", soil_moisture)
]:

    latest = ee.Image(
        collection.sort(
            "system:time_start", False
        ).first()
    )

    latest_date = latest.date().format(
        "YYYY-MM-dd HH:mm"
    ).getInfo()

    print(f"{name} latest timestamp: {latest_date} UTC")

print("\nAll connectivity checks completed.")
