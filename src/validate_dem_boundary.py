
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.warp import transform_bounds

BASE_DIR = Path(__file__).resolve().parent.parent

DEM_PATH = (
    BASE_DIR / "data" / "raw" / "elevation"
    / "chamoli_dem_full.tif"
)

BOUNDARY_PATH = (
    BASE_DIR / "data/processed/boundaries/chamoli_district_utm44.gpkg"
)

print("\n========== DEM VALIDATION ==========")

if not DEM_PATH.exists():
    raise FileNotFoundError(DEM_PATH)

if not BOUNDARY_PATH.exists():
    raise FileNotFoundError(BOUNDARY_PATH)

# Load district boundary
district = gpd.read_file(BOUNDARY_PATH)

if district.crs is None:
    raise ValueError("District boundary CRS is missing.")

district = district.to_crs("EPSG:32644")

with rasterio.open(DEM_PATH) as src:

    print("\nDEM CRS:", src.crs)
    print("DEM resolution:", src.res)
    print("DEM dimensions:", src.width, "x", src.height)
    print("DEM bounds:", src.bounds)
    print("DEM NoData:", src.nodata)

    if src.crs is None:
        raise ValueError("DEM CRS is missing.")

    # Convert raster footprint to UTM 44N
    raster_bounds = transform_bounds(
        src.crs,
        "EPSG:32644",
        *src.bounds,
        densify_pts=21
    )

    raster_footprint = gpd.GeoSeries(
        [__import__("shapely").geometry.box(*raster_bounds)],
        crs="EPSG:32644"
    ).iloc[0]

    district_geometry = district.geometry.union_all()

    intersection = district_geometry.intersection(raster_footprint)

    district_area = district_geometry.area
    overlap_area = intersection.area

    coverage = (overlap_area / district_area) * 100

    print("\n========== SPATIAL COVERAGE ==========")

    print("District area (sq. km):",
          round(district_area / 1e6, 2))

    print("DEM overlap area (sq. km):",
          round(overlap_area / 1e6, 2))

    print("District coverage by DEM:",
          round(coverage, 2), "%")

    # Check elevation values
    data = src.read(1, masked=True)

    valid = data.compressed()

    print("\n========== ELEVATION VALUES ==========")

    if len(valid) == 0:
        raise ValueError("DEM contains no valid elevation pixels.")

    print("Valid pixels:", len(valid))
    print("Minimum elevation:", round(float(valid.min()), 2), "m")
    print("Maximum elevation:", round(float(valid.max()), 2), "m")
    print("Mean elevation:", round(float(valid.mean()), 2), "m")

    print("\n========== VALIDATION RESULT ==========")

    if coverage >= 99:
        print("PASS: DEM covers practically the entire district.")
    elif coverage >= 90:
        print("WARNING: Some district areas are outside the DEM.")
    else:
        print("FAIL: DEM coverage is insufficient.")

    if coverage < 99:
        print("Do not proceed with district-wide terrain analysis yet.")
