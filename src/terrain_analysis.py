
from pathlib import Path
import subprocess
import rasterio
import numpy as np
import shutil
# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DEM = (
    BASE_DIR / "data" / "processed" / "elevation"
    / "chamoli_dem_clipped.tif"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "terrain"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Output files
# --------------------------------------------------

OUTPUTS = {
    "slope": OUTPUT_DIR / "slope.tif",
    "aspect": OUTPUT_DIR / "aspect.tif",
    "hillshade": OUTPUT_DIR / "hillshade.tif"
}

# --------------------------------------------------
# 3. Check input DEM
# --------------------------------------------------

if not INPUT_DEM.exists():
    raise FileNotFoundError(
        f"Clipped DEM not found: {INPUT_DEM}"
    )

with rasterio.open(INPUT_DEM) as src:

    print("========== INPUT DEM ==========")

    print("CRS:", src.crs)
    print("Resolution:", src.res)
    print("Dimensions:", src.width, "x", src.height)

    if src.crs.to_epsg() != 32644:
        raise ValueError("DEM must use EPSG:32644.")

    if not np.isclose(abs(src.res[0]), 30, atol=0.1):
        raise ValueError("Expected approximately 30 m pixel width.")

    if not np.isclose(abs(src.res[1]), 30, atol=0.1):
        raise ValueError("Expected approximately 30 m pixel height.")

# --------------------------------------------------
# 4. Check GDAL availability
# --------------------------------------------------

if shutil.which("gdaldem") is None:
    raise RuntimeError(
        "gdaldem is not installed or is not available in PATH. "
        "Activate the conda environment that has GDAL installed."
    )

# --------------------------------------------------
# 5. Generate slope
# --------------------------------------------------

print("\nGenerating slope...")

subprocess.run(
    [
        "gdaldem", "slope",
        str(INPUT_DEM),
        str(OUTPUTS["slope"]),
        "-s", "1.0",
        "-compute_edges",
        "-of", "GTiff"
    ],
    check=True
)

# --------------------------------------------------
# 6. Generate aspect
# --------------------------------------------------

print("\nGenerating aspect...")

subprocess.run(
    [
        "gdaldem", "aspect",
        str(INPUT_DEM),
        str(OUTPUTS["aspect"]),
        "-compute_edges",
        "-of", "GTiff"
    ],
    check=True
)

# --------------------------------------------------
# 7. Generate hillshade
# --------------------------------------------------

print("\nGenerating hillshade...")

subprocess.run(
    [
        "gdaldem", "hillshade",
        str(INPUT_DEM),
        str(OUTPUTS["hillshade"]),
        "-az", "315",
        "-alt", "45",
        "-z", "1",
        "-compute_edges",
        "-of", "GTiff"
    ],
    check=True
)

# --------------------------------------------------
# 8. Verify outputs
# --------------------------------------------------

print("\n========== TERRAIN OUTPUTS ==========")

for name, path in OUTPUTS.items():

    if not path.exists():
        raise RuntimeError(f"{name} output was not generated.")

    with rasterio.open(path) as src:

        data = src.read(1, masked=True)
        valid = data.compressed()

        if valid.size == 0:
            raise RuntimeError(f"{name} contains no valid pixels.")

        print(f"\n{name.upper()}")
        print("File:", path)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("Valid pixels:", valid.size)
        print("Minimum:", float(valid.min()))
        print("Maximum:", float(valid.max()))

print("\nTERRAIN ANALYSIS COMPLETED!")
