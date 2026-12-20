
import geopandas as gpd

from config import BOUNDARIES_DIR

path = BOUNDARIES_DIR / "chamoli_district.geojson"

district = gpd.read_file(path)

print("CRS:", district.crs)
print("Number of features:", len(district))
print("Columns:", district.columns.tolist())

print(district.head())

district.plot(
    figsize=(10, 8),
    edgecolor="black",
    color="lightgreen"
)

import matplotlib.pyplot as plt

plt.title("Chamoli District Boundary")
plt.savefig("chamoli_boundary.png", dpi=300)
plt.show()
