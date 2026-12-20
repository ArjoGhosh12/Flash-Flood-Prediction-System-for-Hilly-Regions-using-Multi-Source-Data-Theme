
import ee
import geopandas as gpd
from pathlib import Path
from rasterio.warp import transform_bounds

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

BOUNDARY_PATH = (
    BASE_DIR / "data" / "processed" / "boundaries"
    / "chamoli_district_utm44.gpkg"
)

GEE_PROJECT = "confident-mix-378603"

TARGET_CRS = "EPSG:32644"
BUFFER_METRES = 2000

# --------------------------------------------------
# 2. Initialize Earth Engine
# --------------------------------------------------

print("Initializing Google Earth Engine...")

ee.Initialize(project=GEE_PROJECT)

# --------------------------------------------------
# 3. Load Chamoli boundary
# --------------------------------------------------

print("Loading Chamoli district boundary...")

district = gpd.read_file(BOUNDARY_PATH)

district = district.to_crs(TARGET_CRS)

geometry = district.geometry.union_all()

# Add 2 km buffer
buffered_geometry = geometry.buffer(BUFFER_METRES)

# --------------------------------------------------
# 4. Calculate export bounds
# --------------------------------------------------

minx, miny, maxx, maxy = buffered_geometry.bounds

# Convert projected bounds into geographic coordinates
west, south, east, north = transform_bounds(
    TARGET_CRS,
    "EPSG:4326",
    minx, miny, maxx, maxy,
    densify_pts=21
)

print("\nExport bounds:")
print("West:", west)
print("South:", south)
print("East:", east)
print("North:", north)

# Create Earth Engine rectangle
region = ee.Geometry.Rectangle(
    [west, south, east, north],
    proj="EPSG:4326",
    geodesic=False
)

# --------------------------------------------------
# 5. Load SRTM DEM
# --------------------------------------------------

print("\nLoading SRTM elevation data...")

dem = (
    ee.Image("USGS/SRTMGL1_003")
    .select("elevation")
)

# --------------------------------------------------
# 6. Start export to Google Drive
# --------------------------------------------------

task = ee.batch.Export.image.toDrive(
    image=dem,
    description="Chamoli_SRTM_DEM_Complete",
    folder="FlashFloodData",
    fileNamePrefix="chamoli_dem_full",
    region=region,
    scale=30,
    crs=TARGET_CRS,
    maxPixels=1e13,
    fileFormat="GeoTIFF"
)

task.start()

print("\nDEM export submitted successfully!")
print("Task ID:", task.id)
print("Google Drive folder: FlashFloodData")
print("Expected filename: chamoli_dem_full.tif")
print("Check the task status in Earth Engine.")
