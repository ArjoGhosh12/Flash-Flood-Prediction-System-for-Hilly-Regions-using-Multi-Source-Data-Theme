
import ee
import sys

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from config import (
    GEE_PROJECT,
    REGION_BOUNDS,
    ELEVATION_DIR
)

# Initialize Earth Engine
ee.Initialize(project=GEE_PROJECT)

# Define study region
region = ee.Geometry.Rectangle(REGION_BOUNDS)

# Load SRTM elevation data
dem = ee.Image("USGS/SRTMGL1_003").select("elevation")

# Clip DEM to the study region
dem = dem.clip(region)

# Export to Google Drive
task = ee.batch.Export.image.toDrive(
    image=dem,
    description="Chamoli_SRTM_DEM",
    folder="FlashFloodData",
    fileNamePrefix="chamoli_dem",
    region=region,
    scale=30,
    crs="EPSG:4326",
    maxPixels=1e13,
    fileFormat="GeoTIFF"
)

task.start()

print("SRTM DEM export started.")
print("Task ID:", task.id)
