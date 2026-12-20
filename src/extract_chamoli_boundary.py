
from pathlib import Path

import geopandas as gpd

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "raw" / "boundaries" / "UTTARAKHAND.shp"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "boundaries"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VILLAGE_OUTPUT = OUTPUT_DIR / "chamoli_villages.geojson"
DISTRICT_OUTPUT = OUTPUT_DIR / "chamoli_district.geojson"

# Projected outputs for metric spatial analysis
VILLAGE_PROJECTED = OUTPUT_DIR / "chamoli_villages_utm44.gpkg"
DISTRICT_PROJECTED = OUTPUT_DIR / "chamoli_district_utm44.gpkg"

# UTM Zone 44N
TARGET_CRS = "EPSG:32644"


# --------------------------------------------------
# 2. Load state-wide village boundaries
# --------------------------------------------------

print("Loading Uttarakhand boundary dataset...")

gdf = gpd.read_file(INPUT_PATH)

if gdf.crs is None:
    raise ValueError("Input boundary file has no CRS defined.")

print("Total features:", len(gdf))
print("Source CRS:", gdf.crs)

# Confirm required attribute exists
if "District" not in gdf.columns:
    raise ValueError(
        "District column not found. Available columns: "
        + str(gdf.columns.tolist())
    )


# --------------------------------------------------
# 3. Identify Chamoli records
# --------------------------------------------------

print("\nAvailable district names:")

district_names = sorted(
    gdf["District"].dropna().astype(str).str.strip().unique()
)

print(district_names)

# Case-insensitive district filtering
chamoli = gdf[
    gdf["District"]
    .astype("string")
    .str.strip()
    .str.casefold()
    == "chamoli"
].copy()

if chamoli.empty:
    raise ValueError(
        "No Chamoli records found. Check the district names above."
    )

print("\nChamoli village records:", len(chamoli))


# --------------------------------------------------
# 4. Validate and repair geometries
# --------------------------------------------------

print("\nChecking geometries...")

invalid_before = (~chamoli.geometry.is_valid).sum()

print("Invalid geometries before repair:", invalid_before)

if invalid_before > 0:
    chamoli.geometry = chamoli.geometry.make_valid()

invalid_after = (~chamoli.geometry.is_valid).sum()

print("Invalid geometries after repair:", invalid_after)

if chamoli.geometry.is_empty.any():
    chamoli = chamoli[~chamoli.geometry.is_empty].copy()


# --------------------------------------------------
# 5. Save village boundaries
# --------------------------------------------------

print("\nSaving Chamoli village boundaries...")

# GeoJSON output in EPSG:4326
chamoli_wgs84 = chamoli.to_crs("EPSG:4326")

chamoli_wgs84.to_file(
    VILLAGE_OUTPUT,
    driver="GeoJSON"
)

# Projected output in metres
chamoli_utm = chamoli.to_crs(TARGET_CRS)

chamoli_utm.to_file(
    VILLAGE_PROJECTED,
    driver="GPKG"
)

print("Village boundaries saved.")


# --------------------------------------------------
# 6. Create district boundary using dissolve
# --------------------------------------------------

print("\nCreating Chamoli district polygon...")

district = chamoli.dissolve()

district = district.reset_index(drop=True)

district["District"] = "Chamoli"
district["State"] = "Uttarakhand"

# Save geographic version
district_wgs84 = district.to_crs("EPSG:4326")

district_wgs84.to_file(
    DISTRICT_OUTPUT,
    driver="GeoJSON"
)

# Save projected version
district_utm = district.to_crs(TARGET_CRS)

district_utm.to_file(
    DISTRICT_PROJECTED,
    driver="GPKG"
)


# --------------------------------------------------
# 7. Final verification
# --------------------------------------------------

print("\n========== FINAL RESULTS ==========")

print("Chamoli villages:", len(chamoli))

print("District geometry type:",
      district.geometry.iloc[0].geom_type)

print("District CRS:", district.crs)

print("District area (sq. km):",
      round(district_utm.geometry.area.iloc[0] / 1e6, 2))

print("\nGenerated files:")

for path in [
    VILLAGE_OUTPUT,
    DISTRICT_OUTPUT,
    VILLAGE_PROJECTED,
    DISTRICT_PROJECTED
]:
    print(path)
    print("Exists:", path.exists())

print("\nBOUNDARY EXTRACTION COMPLETED!")
