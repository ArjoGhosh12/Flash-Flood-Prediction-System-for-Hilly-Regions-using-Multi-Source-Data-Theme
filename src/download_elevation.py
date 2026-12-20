
import ee
import geemap
import sys

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from config import (
    GEE_PROJECT,
    REGION_BOUNDS,
    ELEVATION_DIR
)

ee.Initialize(project=GEE_PROJECT)

# Define Chamoli study area
region = ee.Geometry.Rectangle(REGION_BOUNDS)

# Load SRTM 30m elevation
dem = (
    ee.Image("USGS/SRTMGL1_003")
    .select("elevation")
    .clip(region)
)

# Local output path
output = ELEVATION_DIR / "chamoli_dem.tif"

print("Downloading SRTM DEM...")

geemap.download_ee_image(
    dem,
    filename=str(output),
    region=region,
    scale=30,
    crs="EPSG:32644"
)

print("DEM downloaded successfully!")
print("Saved at:", output)
