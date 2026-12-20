
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VILLAGES_FILE = (
    PROJECT_ROOT
    / "data/processed/boundaries/chamoli_villages_utm44.gpkg"
)

RASTER_DIRS = {
    "elevation": PROJECT_ROOT / "data/processed/elevation/chamoli_dem_clipped.tif",
    "slope": PROJECT_ROOT / "data/processed/terrain/slope.tif",
    "aspect": PROJECT_ROOT / "data/processed/terrain/aspect.tif",
    "twi": PROJECT_ROOT / "data/processed/hydrology/twi.tif",
    "flow_accumulation": PROJECT_ROOT / "data/processed/hydrology/flow_accumulation.tif",
    "distance_to_stream": PROJECT_ROOT / "data/processed/hydrology/distance_to_stream.tif",
    "stream_network": PROJECT_ROOT / "data/processed/hydrology/stream_network.tif",
}

OUTPUT_DIR = PROJECT_ROOT / "data/processed/features"
OUTPUT_FILE = OUTPUT_DIR / "chamoli_village_features.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def get_valid_values(masked_array):
    """Return valid, finite raster values as a NumPy array."""

    values = np.ma.asarray(masked_array).compressed()

    if values.size == 0:
        return np.array([], dtype=float)

    values = values.astype(float)
    return values[np.isfinite(values)]


def calculate_statistics(values, prefix):
    """Calculate common statistical features."""

    if len(values) == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def extract_raster_values(dataset, geometry):
    """Extract raster pixels covered by a village polygon."""

    try:
        result, _ = mask(
            dataset,
            [geometry],
            crop=True,
            all_touched=False,
            filled=False
        )
    except ValueError:
        return np.array([], dtype=float)

    values = get_valid_values(result[0])

    # Retry for very small polygons that contain no pixel centres.
    if values.size == 0:
        try:
            result, _ = mask(
                dataset,
                [geometry],
                crop=True,
                all_touched=True,
                filled=False
            )
            values = get_valid_values(result[0])
        except ValueError:
            pass

    return values


# ---------------------------------------------------------
# 3. LOAD VILLAGE BOUNDARIES
# ---------------------------------------------------------

print("\nLoading Chamoli village boundaries...")

villages = gpd.read_file(VILLAGES_FILE)

if villages.empty:
    raise ValueError("Village boundary file contains no records.")

if villages.crs is None:
    raise ValueError("Village boundary file has no CRS.")

print("Total village records:", len(villages))
print("Village CRS:", villages.crs)


# ---------------------------------------------------------
# 4. OPEN RASTERS AND CHECK CRS
# ---------------------------------------------------------

print("\nOpening raster datasets...")

rasters = {}

try:
    for name, path in RASTER_DIRS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing raster: {path}"
            )

        dataset = rasterio.open(path)
        rasters[name] = dataset

        print(
            f"{name}: CRS={dataset.crs}, "
            f"resolution={dataset.res}"
        )

    reference_crs = rasters["elevation"].crs

    if reference_crs is None:
        raise ValueError("Elevation raster has no CRS.")

    for name, dataset in rasters.items():
        if dataset.crs != reference_crs:
            raise ValueError(
                f"CRS mismatch: {name} has {dataset.crs}, "
                f"but elevation has {reference_crs}."
            )

    # Reproject village boundaries to the raster CRS.
    villages = villages.to_crs(reference_crs)

    # Check that the rasters have the same pixel grid.
    reference = rasters["elevation"]

    for name, dataset in rasters.items():
        if (
            dataset.width != reference.width
            or dataset.height != reference.height
            or not dataset.transform.almost_equals(reference.transform)
        ):
            raise ValueError(
                f"Raster grid mismatch: {name}. "
                "All input rasters must be aligned."
            )

    print("\nAll rasters opened and grid alignment verified.")

    # -----------------------------------------------------
    # 5. PROCESS EACH VILLAGE
    # -----------------------------------------------------

    print("\nExtracting features for villages...\n")

    results = []

    for index, village in villages.iterrows():

        geometry = village.geometry

        if geometry is None or geometry.is_empty:
            print(f"Skipping village row {index}: empty geometry.")
            continue

        # Preserve village identification fields.
        row = {
            "village_name": village.get("Vill_name", None),
            "village_lgd_code": village.get("Vill_LGD", None),
            "district": village.get("District", "Chamoli"),
        }

        row["village_area_km2"] = geometry.area / 1_000_000

        # Extract each raster's pixel values.
        extracted = {}

        for raster_name, dataset in rasters.items():
            extracted[raster_name] = extract_raster_values(
                dataset,
                geometry
            )

        # ---------------------------------------------
        # ELEVATION FEATURES
        # ---------------------------------------------

        row.update(
            calculate_statistics(
                extracted["elevation"],
                "elevation"
            )
        )

        # ---------------------------------------------
        # SLOPE FEATURES
        # ---------------------------------------------

        row.update(
            calculate_statistics(
                extracted["slope"],
                "slope"
            )
        )

        # ---------------------------------------------
        # ASPECT FEATURES
        # ---------------------------------------------

        aspect = extracted["aspect"]

        if len(aspect) > 0:

            # Aspect is measured clockwise from north.
            aspect_radians = np.deg2rad(aspect)

            northness = np.cos(aspect_radians)
            eastness = np.sin(aspect_radians)

            mean_northness = float(np.mean(northness))
            mean_eastness = float(np.mean(eastness))

            row["aspect_northness"] = mean_northness
            row["aspect_eastness"] = mean_eastness

            # Circular mean direction.
            row["aspect_mean_degrees"] = float(
                np.degrees(
                    np.arctan2(
                        mean_eastness,
                        mean_northness
                    )
                ) % 360
            )

        else:
            row["aspect_northness"] = np.nan
            row["aspect_eastness"] = np.nan
            row["aspect_mean_degrees"] = np.nan

        # ---------------------------------------------
        # TERRAIN WETNESS INDEX
        # ---------------------------------------------

        twi = extracted["twi"]

        row.update(
            calculate_statistics(twi, "twi")
        )

        # ---------------------------------------------
        # FLOW ACCUMULATION FEATURES
        # ---------------------------------------------

        flow = extracted["flow_accumulation"]

        if len(flow) > 0:

            row["flow_accumulation_p90"] = float(
                np.percentile(flow, 90)
            )

            row["flow_accumulation_p95"] = float(
                np.percentile(flow, 95)
            )

            row["flow_accumulation_log_mean"] = float(
                np.mean(np.log1p(np.maximum(flow, 0)))
            )

        else:
            row["flow_accumulation_p90"] = np.nan
            row["flow_accumulation_p95"] = np.nan
            row["flow_accumulation_log_mean"] = np.nan

        row.update(
            calculate_statistics(
                flow,
                "flow_accumulation"
            )
        )

        # ---------------------------------------------
        # DISTANCE TO STREAM FEATURES
        # ---------------------------------------------

        distance = extracted["distance_to_stream"]

        row.update(
            calculate_statistics(
                distance,
                "distance_to_stream"
            )
        )

        if len(distance) > 0:

            row["area_within_100m_stream_pct"] = float(
                np.mean(distance <= 100) * 100
            )

            row["area_within_250m_stream_pct"] = float(
                np.mean(distance <= 250) * 100
            )

            row["area_within_500m_stream_pct"] = float(
                np.mean(distance <= 500) * 100
            )

        else:
            row["area_within_100m_stream_pct"] = np.nan
            row["area_within_250m_stream_pct"] = np.nan
            row["area_within_500m_stream_pct"] = np.nan

        # ---------------------------------------------
        # STREAM NETWORK FEATURES
        # ---------------------------------------------

        stream = extracted["stream_network"]

        if len(stream) > 0:

            row["stream_pixel_count"] = int(
                np.count_nonzero(stream > 0)
            )

            row["stream_pixel_percentage"] = float(
                np.mean(stream > 0) * 100
            )

        else:
            row["stream_pixel_count"] = 0
            row["stream_pixel_percentage"] = np.nan

        results.append(row)

        # Progress display.
        processed = len(results)

        if processed % 100 == 0:
            print(
                f"Processed {processed}/{len(villages)} villages..."
            )

    # -----------------------------------------------------
    # 6. SAVE FEATURE DATASET
    # -----------------------------------------------------

    feature_df = pd.DataFrame(results)

    feature_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print("\n========================================")
    print("VILLAGE FEATURE EXTRACTION COMPLETED")
    print("========================================")

    print("Total villages in source:", len(villages))
    print("Villages processed:", len(feature_df))
    print("Total features:", len(feature_df.columns))

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nDataset shape:", feature_df.shape)

    print("\nFirst five records:")
    print(feature_df.head())

finally:
    for dataset in rasters.values():
        dataset.close()
