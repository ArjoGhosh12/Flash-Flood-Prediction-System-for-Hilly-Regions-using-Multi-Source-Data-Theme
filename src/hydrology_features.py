
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

HYDRO_DIR = BASE_DIR / "data" / "processed" / "hydrology"
TERRAIN_DIR = BASE_DIR / "data" / "processed" / "terrain"

ACCUMULATION_PATH = HYDRO_DIR / "flow_accumulation.tif"
STREAM_PATH = HYDRO_DIR / "stream_network.tif"
SLOPE_PATH = TERRAIN_DIR / "slope.tif"

TWI_OUTPUT = HYDRO_DIR / "twi.tif"
DISTANCE_OUTPUT = HYDRO_DIR / "distance_to_stream.tif"

# --------------------------------------------------
# 2. Check inputs
# --------------------------------------------------

for path in [
    ACCUMULATION_PATH,
    STREAM_PATH,
    SLOPE_PATH
]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

# --------------------------------------------------
# 3. Read and validate raster alignment
# --------------------------------------------------

with rasterio.open(ACCUMULATION_PATH) as acc_src, \
     rasterio.open(STREAM_PATH) as stream_src, \
     rasterio.open(SLOPE_PATH) as slope_src:

    reference = acc_src

    for name, src in [
        ("Stream", stream_src),
        ("Slope", slope_src)
    ]:
        if (
            src.crs != reference.crs
            or src.transform != reference.transform
            or src.width != reference.width
            or src.height != reference.height
        ):
            raise ValueError(
                f"{name} raster is not aligned with accumulation raster."
            )

    if reference.crs.to_epsg() != 32644:
        raise ValueError("Expected EPSG:32644.")

    cell_width = abs(reference.transform.a)
    cell_height = abs(reference.transform.e)

    if not np.isclose(cell_width, cell_height):
        raise ValueError("This implementation expects square pixels.")

    cell_size = cell_width

    accumulation = acc_src.read(1, masked=True).astype("float64")
    streams = stream_src.read(1, masked=True)
    slope = slope_src.read(1, masked=True).astype("float64")

    profile = reference.profile.copy()

    print("Raster dimensions:", reference.width, "x", reference.height)
    print("Cell size:", cell_size, "metres")

# --------------------------------------------------
# 4. Calculate Terrain Wetness Index
# --------------------------------------------------

print("\nCalculating Terrain Wetness Index...")

acc_data = accumulation.filled(np.nan)
slope_data = slope.filled(np.nan)

valid = (
    np.isfinite(acc_data)
    & np.isfinite(slope_data)
    & (acc_data >= 0)
    & (slope_data >= 0)
)

# D8 contributing cell count converted to
# approximate specific catchment area (m2/m).
specific_area = (acc_data + 1.0) * cell_size

# Convert slope from degrees to radians.
slope_radians = np.radians(slope_data)

# Avoid division by zero on nearly flat terrain.
minimum_slope_degrees = 0.1

slope_radians = np.maximum(
    slope_radians,
    np.radians(minimum_slope_degrees)
)

twi = np.full(acc_data.shape, np.nan, dtype=np.float32)

twi[valid] = np.log(
    specific_area[valid] / np.tan(slope_radians[valid])
).astype(np.float32)

# --------------------------------------------------
# 5. Save TWI raster
# --------------------------------------------------

nodata = -9999.0

twi_to_save = np.where(
    np.isfinite(twi),
    twi,
    nodata
).astype(np.float32)

twi_profile = profile.copy()
twi_profile.update(
    dtype="float32",
    count=1,
    nodata=nodata,
    compress="deflate"
)

with rasterio.open(TWI_OUTPUT, "w", **twi_profile) as dst:
    dst.write(twi_to_save, 1)

# --------------------------------------------------
# 6. Calculate distance to streams
# --------------------------------------------------

print("\nCalculating distance to drainage network...")

stream_data = streams.filled(0)

stream_mask = (
    (stream_data > 0)
    & (~np.ma.getmaskarray(streams))
)

if not np.any(stream_mask):
    raise ValueError(
        "No stream cells found. Check stream extraction threshold."
    )

# Distance transform measures distance to nearest stream cell.
distance = distance_transform_edt(
    ~stream_mask,
    sampling=(cell_height, cell_width)
).astype(np.float32)

# Preserve NoData cells from the accumulation raster.
acc_mask = np.ma.getmaskarray(accumulation)

distance[acc_mask] = nodata

distance_profile = profile.copy()
distance_profile.update(
    dtype="float32",
    count=1,
    nodata=nodata,
    compress="deflate"
)

with rasterio.open(DISTANCE_OUTPUT, "w", **distance_profile) as dst:
    dst.write(distance, 1)

# --------------------------------------------------
# 7. Report results
# --------------------------------------------------

print("\n========== HYDROLOGICAL FEATURES ==========")

print("TWI output:", TWI_OUTPUT)
print("Distance output:", DISTANCE_OUTPUT)

print("Stream cells:", int(stream_mask.sum()))

valid_twi = twi[np.isfinite(twi)]

print("\nTWI statistics:")
print("Minimum:", float(valid_twi.min()))
print("Maximum:", float(valid_twi.max()))
print("Mean:", float(valid_twi.mean()))

valid_distance = distance[distance != nodata]

print("\nDistance to stream statistics:")
print("Minimum:", float(valid_distance.min()), "m")
print("Maximum:", float(valid_distance.max()), "m")
print("Mean:", float(valid_distance.mean()), "m")

print("\nHYDROLOGICAL FEATURE GENERATION COMPLETED!")
