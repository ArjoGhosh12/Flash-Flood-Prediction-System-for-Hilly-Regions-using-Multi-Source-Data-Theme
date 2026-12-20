
from pathlib import Path

import geopandas as gpd
import rasterio
import numpy as np

from rasterio.mask import mask
from shapely.geometry import mapping, box
from rasterio.warp import transform_bounds

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DEM_PATH = (
    BASE_DIR / "data" / "raw" / "elevation"
    / "chamoli_dem_full.tif"
)

BOUNDARY_PATH = (
    BASE_DIR / "data" / "processed" / "boundaries"
    / "chamoli_district_utm44.gpkg"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "elevation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "chamoli_dem_clipped.tif"

TARGET_CRS = "EPSG:32644"

# --------------------------------------------------
# 2. Check input files
# --------------------------------------------------

if not DEM_PATH.exists():
    raise FileNotFoundError(f"DEM not found: {DEM_PATH}")

if not BOUNDARY_PATH.exists():
    raise FileNotFoundError(f"Boundary not found: {BOUNDARY_PATH}")

# --------------------------------------------------
# 3. Load district boundary
# --------------------------------------------------

print("Loading Chamoli district boundary...")

district = gpd.read_file(BOUNDARY_PATH)

if district.crs is None:
    raise ValueError("Boundary CRS is missing.")

district = district.to_crs(TARGET_CRS)

district_geometry = district.geometry.union_all()

if district_geometry.is_empty:
    raise ValueError("District geometry is empty.")

# --------------------------------------------------
# 4. Open DEM and verify coverage
# --------------------------------------------------

print("\nOpening DEM...")

with rasterio.open(DEM_PATH) as src:

    if src.crs is None:
        raise ValueError("DEM CRS is missing.")

    print("DEM CRS:", src.crs)
    print("DEM resolution:", src.res)

    # Transform raster footprint into UTM 44N
    bounds = transform_bounds(
        src.crs,
        TARGET_CRS,
        *src.bounds,
        densify_pts=21
    )

    raster_footprint = box(*bounds)

    intersection = district_geometry.intersection(
        raster_footprint
    )

    coverage = (
        intersection.area / district_geometry.area
    ) * 100

    print("\nDistrict coverage:", round(coverage, 3), "%")

    if coverage < 99.5:
        raise ValueError(
            "DEM coverage is insufficient. "
            "Required: at least 99.5%. "
            f"Current: {coverage:.2f}%"
        )

    # --------------------------------------------------
    # 5. Reproject boundary if necessary
    # --------------------------------------------------

    if src.crs != TARGET_CRS:
        raise ValueError(
            "DEM must be in EPSG:32644 before clipping. "
            "Reproject it first."
        )

    # --------------------------------------------------
    # 6. Clip DEM using district geometry
    # --------------------------------------------------

    print("\nClipping DEM to Chamoli boundary...")

    clipped, clipped_transform = mask(
        src,
        [mapping(district_geometry)],
        crop=True,
        nodata=src.nodata,
        filled=True,
        all_touched=False
    )

    # --------------------------------------------------
    # 7. Prepare output metadata
    # --------------------------------------------------

    output_meta = src.meta.copy()

    output_meta.update({
        "driver": "GTiff",
        "height": clipped.shape[1],
        "width": clipped.shape[2],
        "transform": clipped_transform,
        "crs": TARGET_CRS,
        "nodata": src.nodata,
        "compress": "deflate",
        "predictor": 2
    })

    # --------------------------------------------------
    # 8. Save clipped DEM
    # --------------------------------------------------

    with rasterio.open(OUTPUT_PATH, "w", **output_meta) as dst:
        dst.write(clipped)

    # --------------------------------------------------
    # 9. Calculate elevation statistics
    # --------------------------------------------------

    valid = clipped[0]

    if src.nodata is not None:
        valid = valid[valid != src.nodata]

    valid = valid[np.isfinite(valid)]

    if valid.size == 0:
        raise ValueError("Clipped DEM has no valid elevation pixels.")

    print("\n========== CLIPPED DEM STATISTICS ==========")

    print("Output:", OUTPUT_PATH)
    print("Dimensions:", clipped.shape[2], "x", clipped.shape[1])
    print("Resolution:", src.res)
    print("Valid pixels:", valid.size)
    print("Minimum elevation:", float(valid.min()), "m")
    print("Maximum elevation:", float(valid.max()), "m")
    print("Mean elevation:", round(float(valid.mean()), 2), "m")

print("\nDEM CLIPPING COMPLETED SUCCESSFULLY!")
