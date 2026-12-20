# FloodWatch — Flash Flood Hazard Assessment for Hilly Regions

Research prototype for **Chamoli district, Uttarakhand, India**.
Built for Problem Statement ID 26192: *Flash Flood Prediction System for Hilly Regions using Multi-Source Data*.


---

## Overview

FloodWatch combines terrain, hydrology, satellite rainfall, soil moisture and historical disaster records to answer three questions:

- **Where** is the terrain naturally susceptible to flash floods?
- **When** do environmental conditions indicate elevated hazard?
- **Which villages** have the highest combined (static × dynamic) hazard score?

Results are served by a FastAPI backend and visualised in a React dashboard. A scheduler can refresh recent observations and alerts periodically.

## Architecture

```mermaid
flowchart TD
    A[DEM and village boundaries] --> B[Terrain and hydrology]
    B --> C[Static village susceptibility]
    D[Rainfall and soil moisture] --> E[Temporal feature engineering]
    F[Historical disaster inventory] --> G[Flood labels]
    E --> H[ML training and inference]
    G --> H
    C --> I[Composite village hazard]
    H --> I
    J[Open-Meteo forecasts] --> K[FastAPI]
    I --> K
    K --> L[React dashboard]
```

## Data sources

| Source | Data | Role |
|---|---|---|
| NASA GPM IMERG V07 (`NASA/GPM_L3/IMERG_V07`) | Satellite precipitation | Daily and cumulative rainfall, spatial maximum rainfall |
| ECMWF ERA5-Land (`ECMWF/ERA5_LAND/DAILY_AGGR`) | Soil moisture | Daily saturation and rolling statistics |
| Google Earth Engine | Access and processing platform | Retrieval of the two datasets above |
| Digital Elevation Model (~30 m) | Elevation raster | Slope, drainage and terrain analysis |
| Uttarakhand village boundaries (`data/raw/boundaries/`) | District and village polygons | Clipping, zonal statistics, mapping |
| India Flood Inventory v3 (`data/raw/flood_history/source/`) | Dated disaster records | Candidate flood events and labels |
| Open-Meteo | Weather forecasts | Forecast display (not used for inference) |

> Exact DEM product and boundary publisher are not recorded in the code. Confirm and cite them before publication.

## How the calculations work

### 1. Terrain and hydrology
The DEM is clipped to the district. Slope, aspect, hillshade, flow direction, flow accumulation, stream network, distance to stream and TWI (topographic wetness index) are derived, then summarised per village polygon (zonal statistics).

TWI = ln(a / tan β), where *a* is specific contributing area and *β* is slope angle.

### 2. Static susceptibility
Village features are min-max normalised to [0, 1] (inverted where marked) and combined with fixed weights:

| Feature | Weight | Direction |
|---|---|---|
| Mean TWI (`twi_mean`) | 0.25 | higher → more susceptible |
| Distance to stream (`distance_to_stream_mean`) | 0.25 | closer → more susceptible |
| Log flow accumulation (`flow_accumulation_log_mean`) | 0.20 | higher → more susceptible |
| Area within 250 m of stream (`area_within_250m_stream_pct`) | 0.15 | higher → more susceptible |
| Mean elevation (`elevation_mean`) | 0.10 | lower → more susceptible |
| Mean slope (`slope_mean`) | 0.05 | flatter → more susceptible |

`S = Σ wⱼ · xⱼ_norm`. The weights are heuristic, not learned or validated.

### 3. Labels and environmental predictors
- Historical records are cleaned and reviewed. Events are split into **verified** and **provisional**; multi-district records, invalid dates and non-flood hazards are set aside for manual review.
- Flood days are labelled `1`. Days within a **7-day buffer** around events are excluded as uncertain. Remaining days receive **provisional non-event** labels (`label_mode: experimental_assumed_non_events`).

The eight predictors used by the models:

| Predictor | Description |
|---|---|
| `forecast_rainfall_daily_mm` | Daily rainfall |
| `forecast_rainfall_spatial_max_mm` | Maximum rainfall across the district |
| `forecast_rainfall_sum_3d` | 3-day cumulative rainfall |
| `forecast_rainfall_sum_7d` | 7-day cumulative rainfall |
| `forecast_soil_moisture_daily` | Daily soil moisture |
| `forecast_soil_moisture_mean_7d` | 7-day mean soil moisture |
| `forecast_antecedent_precipitation_index` | `API_t = R_t + 0.85 · API_(t-1)` (30-day warm-up) |
| `forecast_rainfall_3d_soil_interaction` | 3-day rainfall × soil moisture |

Despite the `forecast_` prefix, these are **observation-derived** features, lagged so that day *t* is assessed using data up to *t-1*.

### 4. Rule-based baseline
`D = Σ weight · clip(feature / reference, 0, 1)`, clipped to [0, 1]:

| Feature | Weight | Reference scale |
|---|---|---|
| Daily rainfall | 0.30 | 100 mm |
| 3-day rainfall | 0.25 | 200 mm |
| 7-day rainfall | 0.15 | 350 mm |
| Soil moisture | 0.20 | 0.50 |
| API | 0.10 | 150 |

### 5. Machine learning
Logistic Regression, Random Forest and XGBoost are trained on the eight predictors with a chronological split (train through 2019-12-31, test from 2020-01-31). Preprocessing is fitted inside the training pipeline and models are saved to `models/*.joblib` and reused for inference. The default model in the API is logistic regression.

### 6. Composite hazard

`H(i, t) = S(i) × P(t)`

`S(i)` is village static susceptibility and `P(t)` is the district-level ML score (or the rule-based index for the baseline). Example: 0.8 × 0.75 = 0.60 → High.

| Score | Category |
|---|---|
| 0 – <0.2 | Very Low |
| 0.2 – <0.4 | Low |
| 0.4 – <0.6 | Moderate |
| 0.6 – <0.8 | High |
| 0.8 – 1 | Very High |

Village-to-village variation comes **only** from static susceptibility. There are no independent village-level weather predictions.

## Project structure

```
.
├── backend/            FastAPI app (main.py, live_router.py, services.py, live_services.py, schemas.py, config.py)
├── frontend/           React 19 + Vite + Tailwind 4 + Leaflet + Recharts dashboard
├── src/                Data processing, training and live-pipeline scripts
├── notebooks/          Rainfall, soil moisture, DEM and flood-history collection notebooks
├── models/             Saved logistic_regression / random_forest / xgboost .joblib files
├── data/
│   ├── raw/            Original source data (boundaries, DEM, flood history, rainfall, soil moisture, live)
│   ├── processed/      Cleaned and derived features, hydrology/terrain rasters, hazard outputs
│   ├── integrated/     Joined datasets (daily, historical, spatial)
│   └── ml/             Train/test datasets and ml_configuration.json
├── outputs/            Evaluation, maps, ML hazard outputs, live predictions and alerts
└── requirements.txt
```

### `src/` scripts by stage

| Stage | Scripts |
|---|---|
| Setup and boundaries | `config.py`, `test_gee.py`, `test_earth_engine.py`, `inspect_boundaries.py`, `check_boundaries.py`, `extract_chamoli_boundary.py` |
| Elevation | `download_elevation.py`, `elevation.py`, `export_complete_dem.py`, `clip_dem.py`, `validate_dem_boundary.py` |
| Terrain and spatial | `terrain_analysis.py`, `hydrology_analysis.py`, `hydrology_features.py`, `village_feature_extraction.py`, `spatial_data_integration.py`, `flood_susceptibility.py` |
| Historical data | `build_chamoli_seed.py`, `create_flood_inventory.py`, `flood_history_preprocessing.py`, `historical_flood_verification.py`, `historical_label_generation.py`, `validate_historical_environmental_data.py`, `historical_temporal_integration.py`, `historical_advanced_feature_engineering.py`, `historical_eda.py`, `historical_feature_visualization.py`, `historical_ml_dataset_preparation.py` |
| Baseline and ML | `dynamic_hazard_index.py`, `composite_flood_risk.py`, `ml_training_utils.py`, `train_logistic_regression.py`, `train_random_forest.py`, `train_xgboost.py`, `compare_ml_models.py`, `ml_dynamic_hazard.py`, `ml_spatial_hazard.py`, `ml_hazard_mapping.py` |
| Live pipeline | `live_environmental_ingestion.py`, `validate_live_environmental_data.py`, `live_feature_engineering.py`, `live_ml_inference.py`, `weather_forecast.py`, `alert_engine.py`, `scheduler.py` |

## Setup

### Prerequisites
- Python 3.10+ (developed on 3.13) and Node.js 18+
- A Google Earth Engine account and a Cloud project with Earth Engine enabled

### Backend

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `requirements.txt` currently lists only the geospatial/EE packages (`earthengine-api`, `geemap`, `pandas`, `numpy`, `geopandas`, `rasterio`, `rioxarray`, `shapely`, `pyproj`, `matplotlib`). The backend and ML code also import **FastAPI, uvicorn, scikit-learn, xgboost, joblib, requests, APScheduler and python-dotenv**, so install them too (and consider adding them to the file):
>
> ```bash
> pip install fastapi uvicorn scikit-learn xgboost joblib requests apscheduler python-dotenv
> ```

Authenticate with Earth Engine and set your project ID in a `.env` file at the project root:

```bash
earthengine authenticate
```
```
GEE_PROJECT_ID=your-gcp-project-id
```

**Never commit `.env` or credentials.**

### Run the API

```bash
uvicorn backend.main:app --reload
```

API docs: http://localhost:8000/docs

### Run the dashboard

```bash
cd frontend
npm install
npm run dev
```

Dashboard: http://localhost:5173. The API base URL defaults to `http://127.0.0.1:8000`; override it with `VITE_API_BASE_URL`.

### Periodic live monitoring

```bash
python src/scheduler.py
```

Runs, in order: live ingestion → validation → feature engineering → ML inference → weather forecast → alert engine. If an ML step fails, the weather forecast and alert engine still run, and the alert engine reports the pipeline failure so stale data is not mistaken for "safe". Status and logs are written to `outputs/live/`. Live ingestion pulls the last 60 days from Earth Engine.

Existing datasets and trained models in `data/` and `models/` must be present for inference.

## API endpoints

**Historical / spatial** (`backend/main.py`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service info |
| GET | `/api/models` | Available models |
| GET | `/api/dates` | Available dates |
| POST | `/api/predict` | Prediction for a date and model |
| GET | `/api/environment` | Environmental conditions |
| GET | `/api/villages` | Village hazard table |
| GET | `/api/spatial-summary` | Hazard category summary |
| GET | `/api/map` | Map data |
| GET | `/api/flood-events` | Historical flood events |
| GET | `/api/model-performance` | Model evaluation metrics |

Live endpoints from `backend/live_router.py` (`/predictions`, `/prediction`, `/weather`, `/data-quality`, `/environment`, `/alerts`, `/pipeline-status`, `/map`, `/villages`, `/summary`) are mounted as a router. Check `/docs` for the exact URL prefix.

## Evaluation

| Split | Samples | Positives | Period |
|---|---|---|---|
| Train | 1,547 | 4 | 2015-04-04 → 2019-12-31 |
| Test | 1,326 | 1 | 2020-01-31 → 2023-12-31 |

Test-set results (from `outputs/ml/comparison/model_comparison.csv`):

| Model | Recall | Precision | False-positive rate | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 1.00 (1/1) | 0.004 | 0.193 | 0.834 |
| Random Forest | 0.00 | 0.00 | 0.107 | 0.731 |
| XGBoost | 0.00 | 0.00 | 0.030 | 0.097 |

With **one** positive test event, these numbers are anecdotal. Accuracy is misleading at this imbalance, and logistic regression's perfect recall came with about 256 false alarms on 1,325 non-event days. The results are insufficient to establish operational reliability.

## Limitations

- Extremely few verified flood events; most negative labels are provisional assumptions.
- The dynamic score is district-level. Village differences come only from static terrain susceptibility.
- Seven-day weather forecasts are shown separately and are **not** a seven-day flood prediction.
- Satellite and reanalysis data have latency. A scheduler refresh does not guarantee fresh observations.
- Weights, reference scales and thresholds are heuristic and uncalibrated.
- The problem statement mentions IoT sensors and slope-stability models. Neither is implemented here.

## Future work

Expand verified flood records; event-based validation and probability calibration; lower-latency observations and ground sensors; village-level meteorology; forecast-driven inference; slope-stability and landslide modelling; exposure and vulnerability layers.

## Housekeeping before sharing or publishing

- Remove `frontend/node_modules/`, `__pycache__/` and `.env` from the repository and add them to `.gitignore`.
- Large rasters and shapefiles in `data/` are better kept out of Git (use Git LFS or external storage).
- Complete `requirements.txt` as noted above.

## Verification note

This README was checked against the project source: susceptibility and baseline weights, the 7-day label buffer, the API decay of 0.85, the composite formula, hazard thresholds, API routes, the scheduler order and the model comparison CSV. The full pipeline was not re-run, and DEM and boundary provenance remain unconfirmed.

## Disclaimer

This is an academic research prototype provided without warranty. It must not be used for emergency decision-making.