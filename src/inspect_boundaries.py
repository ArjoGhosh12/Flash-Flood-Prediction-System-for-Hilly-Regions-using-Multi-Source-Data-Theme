
import geopandas as gpd
from pathlib import Path

boundary_dir = Path("data/raw/boundaries")

# Find shapefiles recursively
files = list(boundary_dir.rglob("*.shp"))

print("Total shapefiles found:", len(files))

for file in files:

    print("\nFile:", file)

    gdf = gpd.read_file(file)

    print("CRS:", gdf.crs)
    print("Columns:", gdf.columns.tolist())
    print("Number of features:", len(gdf))

    print(gdf.head(3))
