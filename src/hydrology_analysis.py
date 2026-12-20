from pathlib import Path
import numpy as np
import rasterio

from whitebox.whitebox_tools import WhiteboxTools

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DEM_PATH = (
    BASE_DIR / "data" / "processed" / "elevation"
    / "chamoli_dem_clipped.tif"
)

# Cleaned copy of the DEM with a proper NoData value
DEM_CLEAN = (
    BASE_DIR / "data" / "processed" / "elevation"
    / "chamoli_dem_clipped_nodata.tif"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "hydrology"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILLED_DEM = OUTPUT_DIR / "dem_filled.tif"
FLOW_DIRECTION = OUTPUT_DIR / "flow_direction.tif"
FLOW_ACCUMULATION = OUTPUT_DIR / "flow_accumulation.tif"
STREAM_NETWORK = OUTPUT_DIR / "stream_network.tif"

# --------------------------------------------------
# 2. Settings
# --------------------------------------------------

NODATA_VALUE = -9999.0

# Anything at or below this elevation (m) is treated as a fill value,
# not real terrain. Chamoli's real terrain is roughly 800-7800 m.
MIN_VALID_ELEVATION = 200.0

# 1000 cells * 30 m * 30 m = 0.9 km2 contributing area
STREAM_THRESHOLD = 1000

# --------------------------------------------------
# 3. Check input and prepare DEM with NoData
# --------------------------------------------------

if not DEM_PATH.exists():
    raise FileNotFoundError(f"DEM not found: {DEM_PATH}")

with rasterio.open(DEM_PATH) as src:

    if src.crs is None or src.crs.to_epsg() != 32644:
        raise ValueError("DEM must use EPSG:32644.")

    print("DEM CRS:", src.crs)
    print("DEM resolution:", src.res)
    print("DEM dtype:", src.dtypes[0])
    print("DEM NoData in metadata:", src.nodata)

    dem = src.read(1).astype("float32")
    profile = src.profile.copy()
    original_nodata = src.nodata

# Build the invalid-pixel mask
invalid = ~np.isfinite(dem)

if original_nodata is not None:
    invalid |= np.isclose(dem, original_nodata)

invalid |= dem <= MIN_VALID_ELEVATION

total = dem.size
n_invalid = int(invalid.sum())

print(f"\nInvalid/fill pixels: {n_invalid} of {total} "
      f"({100 * n_invalid / total:.1f}%)")

if n_invalid == total:
    raise ValueError("All DEM pixels were flagged as invalid.")

dem[invalid] = NODATA_VALUE

valid_vals = dem[~invalid]
print("Valid elevation range: "
      f"{valid_vals.min():.1f} to {valid_vals.max():.1f} m")

profile.update(
    dtype="float32",
    nodata=NODATA_VALUE,
    compress="lzw",
    count=1
)

with rasterio.open(DEM_CLEAN, "w", **profile) as dst:
    dst.write(dem, 1)

print("Clean DEM written to:", DEM_CLEAN)

# --------------------------------------------------
# 4. Initialize WhiteboxTools
# --------------------------------------------------

wbt = WhiteboxTools()

wbt.set_working_dir(str(OUTPUT_DIR))
wbt.verbose = True

# --------------------------------------------------
# 5. Fill DEM depressions
# --------------------------------------------------

print("\n1. Filling DEM depressions...")

wbt.fill_depressions(
    dem=str(DEM_CLEAN),
    output=str(FILLED_DEM)
)

if not FILLED_DEM.exists():
    raise RuntimeError("Depression-filled DEM was not generated.")

# --------------------------------------------------
# 6. Calculate D8 flow direction
# --------------------------------------------------

print("\n2. Calculating D8 flow direction...")

wbt.d8_pointer(
    dem=str(FILLED_DEM),
    output=str(FLOW_DIRECTION),
    esri_pntr=False
)

if not FLOW_DIRECTION.exists():
    raise RuntimeError("Flow direction raster was not generated.")

# --------------------------------------------------
# 7. Calculate D8 flow accumulation
# --------------------------------------------------

print("\n3. Calculating D8 flow accumulation...")

wbt.d8_flow_accumulation(
    i=str(FILLED_DEM),
    output=str(FLOW_ACCUMULATION),
    out_type="cells",
    log=False,
    clip=False,
    pntr=False
)

if not FLOW_ACCUMULATION.exists():
    raise RuntimeError("Flow accumulation was not generated.")

# --------------------------------------------------
# 8. Extract preliminary stream network
# --------------------------------------------------

print("\n4. Extracting preliminary stream network...")

wbt.extract_streams(
    flow_accum=str(FLOW_ACCUMULATION),
    output=str(STREAM_NETWORK),
    threshold=STREAM_THRESHOLD
)

if not STREAM_NETWORK.exists():
    raise RuntimeError("Stream network was not generated.")

# --------------------------------------------------
# 9. Validate outputs
# --------------------------------------------------

print("\n========== HYDROLOGY OUTPUTS ==========")

output_files = [
    FILLED_DEM,
    FLOW_DIRECTION,
    FLOW_ACCUMULATION,
    STREAM_NETWORK
]

for path in output_files:

    with rasterio.open(path) as src:

        data = src.read(1, masked=True)
        valid = data.compressed()

        if valid.size == 0:
            raise RuntimeError(f"No valid data in {path.name}")

        print("\nFile:", path.name)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("NoData:", src.nodata)
        print("Valid pixels:", valid.size)
        print("Minimum:", float(valid.min()))
        print("Maximum:", float(valid.max()))

print("\nHYDROLOGICAL ANALYSIS COMPLETED!")