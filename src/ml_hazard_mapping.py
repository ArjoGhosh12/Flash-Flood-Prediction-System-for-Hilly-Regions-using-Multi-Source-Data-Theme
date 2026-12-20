
import html
import folium
import geopandas as gpd
import pandas as pd

from pathlib import Path

from branca.element import Element


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

BOUNDARY_PATH = (

    BASE_DIR

    / "data/processed/boundaries"

    / "chamoli_villages_utm44.gpkg"

)

HAZARD_PATH = (

    BASE_DIR

    / "outputs/ml_spatial_hazard"

    / "village_ml_hazard.csv"

)

OUTPUT_DIR = BASE_DIR / "outputs/maps"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. LOAD DATA
# ==========================================================

villages = gpd.read_file(BOUNDARY_PATH)

hazard = pd.read_csv(HAZARD_PATH)

print("Village boundaries:", villages.shape)

print("Hazard records:", hazard.shape)

if villages.crs is None:

    raise ValueError("Boundary CRS is missing.")

villages = villages.to_crs("EPSG:4326")

villages = villages.reset_index(drop=True)



# ==========================================================
# 3. PREPARE STABLE VILLAGE MATCHING KEYS
# ==========================================================

import numpy as np
import unicodedata


def normalize_name(value):

    if pd.isna(value):
        return pd.NA

    value = unicodedata.normalize(
        "NFKC", str(value)
    )

    value = " ".join(
        value.strip().casefold().split()
    )

    return value if value else pd.NA


def normalize_code(series):

    codes = pd.to_numeric(
        series,
        errors="coerce"
    )

    codes = codes.where(
        codes.gt(0)
        & codes.mod(1).eq(0)
    )

    return codes.astype("Int64").astype("string")


required_boundary_columns = [
    "Vill_name",
    "Vill_LGD"
]

required_hazard_columns = [
    "village_name",
    "village_lgd_code",
    "spatial_unit_id"
]

for column in required_boundary_columns:

    if column not in villages.columns:
        raise ValueError(
            f"Missing boundary column: {column}"
        )

for column in required_hazard_columns:

    if column not in hazard.columns:
        raise ValueError(
            f"Missing hazard column: {column}"
        )


villages["_name_key"] = (
    villages["Vill_name"]
    .apply(normalize_name)
)

villages["_lgd_key"] = normalize_code(
    villages["Vill_LGD"]
)

hazard["_name_key"] = (
    hazard["village_name"]
    .apply(normalize_name)
)

hazard["_lgd_key"] = normalize_code(
    hazard["village_lgd_code"]
)

MATCH_KEYS = [
    "_lgd_key",
    "_name_key"
]


# ==========================================================
# 4. IDENTIFY AMBIGUOUS VILLAGE RECORDS
# ==========================================================

boundary_ambiguous = (

    villages.duplicated(
        subset=MATCH_KEYS,
        keep=False
    )

    | villages[MATCH_KEYS].isna().any(axis=1)

)

hazard_ambiguous = (

    hazard.duplicated(
        subset=MATCH_KEYS,
        keep=False
    )

    | hazard[MATCH_KEYS].isna().any(axis=1)

)

print(
    "Ambiguous boundary records:",
    boundary_ambiguous.sum()
)

print(
    "Ambiguous hazard records:",
    hazard_ambiguous.sum()
)


# ==========================================================
# 5. MERGE USING VILLAGE IDENTITY
# ==========================================================

villages["_boundary_ambiguous"] = (
    boundary_ambiguous
)

safe_hazard = hazard.loc[
    ~hazard_ambiguous
].copy()

merged = villages.merge(

    safe_hazard,

    on=MATCH_KEYS,

    how="left",

    validate="many_to_one",

    indicator=True,

    suffixes=("_boundary", "")

)

if len(merged) != len(villages):

    raise ValueError(
        "Unexpected change in boundary record count."
    )


# ==========================================================
# 6. HANDLE UNMATCHED AND AMBIGUOUS RECORDS
# ==========================================================

unmatched = (

    merged["_merge"].ne("both")

    | merged["_boundary_ambiguous"]

)

print(
    "Successfully matched:",
    (~unmatched).sum()
)

print(
    "Unmatched or ambiguous:",
    unmatched.sum()
)

merged.loc[
    unmatched,
    "composite_hazard_index"
] = np.nan

merged.loc[
    unmatched,
    "static_susceptibility_index"
] = np.nan

merged.loc[
    unmatched,
    "ml_hazard_score"
] = np.nan

merged.loc[
    unmatched,
    "composite_hazard_level"
] = "Unknown"

merged.loc[
    unmatched,
    "spatial_unit_id"
] = pd.NA

merged.loc[
    unmatched,
    "village_name"
] = merged.loc[
    unmatched,
    "Vill_name"
]

merged["mapping_status"] = np.where(

    unmatched,

    "Unmatched or Ambiguous",

    "Matched"

)


# ==========================================================
# 7. EXPORT MATCHING DIAGNOSTICS
# ==========================================================

diagnostics = merged.loc[
    unmatched
].drop(
    columns="geometry"
)

diagnostics.to_csv(

    OUTPUT_DIR / "unmatched_village_records.csv",

    index=False

)

hazard.loc[hazard_ambiguous].to_csv(

    OUTPUT_DIR / "ambiguous_hazard_records.csv",

    index=False

)

if unmatched.all():

    raise ValueError(
        "No reliable village matches found. "
        "Inspect the matching diagnostics."
    )

merged = gpd.GeoDataFrame(

    merged,

    geometry="geometry",

    crs=villages.crs

)

print("\nVillage identity matching completed.")

print("Final mapped records:", len(merged))

print(
    "Matching percentage:",
    round((~unmatched).mean() * 100, 2),
    "%"
)



# ==========================================================
# 5. CREATE BASE MAP
# ==========================================================

minx, miny, maxx, maxy = merged.total_bounds

center = [

    (miny + maxy) / 2,

    (minx + maxx) / 2

]

m = folium.Map(

    location=center,

    zoom_start=9,

    tiles=None,

    control_scale=True

)

folium.TileLayer(

    "OpenStreetMap",

    name="Street Map"

).add_to(m)

folium.TileLayer(

    "CartoDB positron",

    name="Light Map"

).add_to(m)

folium.TileLayer(

    "CartoDB dark_matter",

    name="Dark Map"

).add_to(m)


# ==========================================================
# 6. HAZARD COLORS
# ==========================================================

COLORS = {

    "Very Low": "#15803d",

    "Low": "#84cc16",

    "Moderate": "#eab308",

    "High": "#f97316",

    "Very High": "#dc2626",

    "Unknown": "#9ca3af"

}


def style_function(feature):

    level = feature["properties"].get(

        "composite_hazard_level",

        "Unknown"

    )

    return {

        "fillColor": COLORS.get(
            level, "#9ca3af"
        ),

        "color": "#374151",

        "weight": 0.5,

        "fillOpacity": 0.75

    }


# ==========================================================
# 7. PREPARE MAP PROPERTIES
# ==========================================================

score_columns = [

    "static_susceptibility_index",

    "ml_hazard_score",

    "composite_hazard_index"

]

for column in score_columns:

    merged[column] = (

        merged[column]

        .round(4)

    )

map_columns = [

    "spatial_unit_id",

    "village_name",

    "date",

    "static_susceptibility_index",

    "ml_hazard_score",

    "composite_hazard_index",

    "composite_hazard_level",

    "prediction_period",

    "model_name",

    "geometry"

]

map_data = merged[map_columns].copy()


# ==========================================================
# 8. ADD VILLAGE POLYGONS
# ==========================================================

folium.GeoJson(

    map_data.to_json(),

    name="ML Composite Hazard",

    style_function=style_function,

    highlight_function=lambda feature: {

        "weight": 2,

        "color": "#111827",

        "fillOpacity": 0.9

    },

    tooltip=folium.GeoJsonTooltip(

        fields=[

            "village_name",

            "composite_hazard_level",

            "composite_hazard_index"

        ],

        aliases=[

            "Village:",

            "Hazard level:",

            "Hazard index:"

        ],

        sticky=True

    ),

    popup=folium.GeoJsonPopup(

        fields=[

            "village_name",

            "date",

            "static_susceptibility_index",

            "ml_hazard_score",

            "composite_hazard_index",

            "composite_hazard_level",

            "prediction_period",

            "model_name"

        ],

        aliases=[

            "Village:",

            "Assessment date:",

            "Static susceptibility:",

            "District ML score:",

            "Composite index:",

            "Hazard level:",

            "Prediction period:",

            "ML model:"

        ]

    )

).add_to(m)


# ==========================================================
# 9. ADD MAP TITLE AND LEGEND
# ==========================================================

selected_date = html.escape(
    str(hazard["date"].iloc[0])
)

model_name = html.escape(
    str(hazard["model_name"].iloc[0])
)

legend_rows = ""

for level, color in COLORS.items():

    legend_rows += f"""

    <div style="margin:5px 0;">

        <span style="
            display:inline-block;
            width:16px;
            height:16px;
            background:{color};
            margin-right:8px;
        "></span>

        {level}

    </div>

    """

legend = f"""

<div style="
    position:fixed;
    bottom:30px;
    left:30px;
    z-index:9999;
    background:white;
    color:#111827;
    padding:16px;
    border-radius:8px;
    box-shadow:0 2px 8px #0004;
    font-size:13px;
">

    <b>Chamoli Flood Hazard</b>

    <hr>

    Date: {selected_date}<br>

    Model: {model_name}

    <hr>

    {legend_rows}

    <hr>

    Experimental historical assessment.<br>

    Not an official flood warning.

</div>

"""

m.get_root().html.add_child(
    Element(legend)
)


# ==========================================================
# 10. SAVE MAP
# ==========================================================

folium.LayerControl().add_to(m)

m.fit_bounds([

    [miny, minx],

    [maxy, maxx]

])

map_path = (

    OUTPUT_DIR

    / "chamoli_ml_hazard_map.html"

)

m.save(str(map_path))

map_data.to_file(

    OUTPUT_DIR / "chamoli_ml_hazard.geojson",

    driver="GeoJSON"

)

print("\nML hazard map generated.")

print("Map location:", map_path)
