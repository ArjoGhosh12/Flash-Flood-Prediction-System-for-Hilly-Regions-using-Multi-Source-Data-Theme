
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Pilot region
REGION_NAME = "Chamoli"
STATE_NAME = "Uttarakhand"

# Approximate bounding box for initial data retrieval.
# Coordinates: West, South, East, North
REGION_BOUNDS = [
    79.0,
    30.0,
    80.0,
    31.5
]

# Date range
START_DATE = "2025-06-01"
END_DATE = "2025-07-01"

# Google Earth Engine project ID
GEE_PROJECT = "confident-mix-378603"

# Data directories
RAW_DIR = BASE_DIR / "data" / "raw"

RAINFALL_DIR = RAW_DIR / "rainfall"
SOIL_MOISTURE_DIR = RAW_DIR / "soil_moisture"
ELEVATION_DIR = RAW_DIR / "elevation"
FLOOD_HISTORY_DIR = RAW_DIR / "flood_history"
BOUNDARIES_DIR = RAW_DIR / "boundaries"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
INTEGRATED_DIR = BASE_DIR / "data" / "integrated"

# Create directories automatically
directories = [
    RAINFALL_DIR,
    SOIL_MOISTURE_DIR,
    ELEVATION_DIR,
    FLOOD_HISTORY_DIR,
    BOUNDARIES_DIR,
    PROCESSED_DIR,
    INTEGRATED_DIR
]

for directory in directories:
    directory.mkdir(parents=True, exist_ok=True)
