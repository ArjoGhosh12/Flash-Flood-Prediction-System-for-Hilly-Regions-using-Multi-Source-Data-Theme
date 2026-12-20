import json
import pandas as pd
from backend.config import HAZARD_COLORS
from backend.services import classify_hazard
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

LIVE_DIR = BASE_DIR / "outputs/live"
PROCESSED_DIR = BASE_DIR / "data/processed/live"


def read_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File unavailable: {path.name}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def get_live_predictions():

    predictions = read_json(
        LIVE_DIR / "latest_ml_predictions.json"
    )

    today = datetime.now(timezone.utc).date()

    for prediction in predictions:

        cutoff = datetime.fromisoformat(
            prediction["observation_cutoff_date"]
        ).date()

        age = (today - cutoff).days

        prediction["observation_age_days"] = age

        prediction["data_freshness"] = (
            "Recent" if 0 <= age <= 2 else "Stale"
        )

    return predictions


def get_live_prediction(model_id):

    predictions = get_live_predictions()

    for prediction in predictions:

        if prediction["model_id"] == model_id:
            return prediction

    raise KeyError(f"Model unavailable: {model_id}")


def get_weather_forecast():

    result = read_json(
        LIVE_DIR / "weather_forecast.json"
    )

    generated = datetime.fromisoformat(
        result["generated_at_utc"]
    )

    age_hours = (
        datetime.now(timezone.utc) - generated
    ).total_seconds() / 3600

    result["age_hours"] = round(age_hours, 2)

    result["data_freshness"] = (
        "Recent" if 0 <= age_hours <= 12 else "Stale"
    )

    return result


def get_live_data_quality():

    return read_json(
        PROCESSED_DIR / "live_data_quality_report.json"
    )


def get_live_environment(model_id):

    prediction = get_live_prediction(model_id)

    df = pd.read_csv(
        PROCESSED_DIR / "live_advanced_features.csv"
    )

    dates = pd.to_datetime(df["date"])

    row = df.loc[
        dates.eq(pd.Timestamp(prediction["date"]))
    ]

    if row.empty:
        raise KeyError("Environmental data unavailable.")

    return json.loads(
        row.tail(1).to_json(orient="records")
    )[0]


def get_live_alerts():

    result = read_json(
        LIVE_DIR / "latest_alerts.json"
    )

    today = datetime.now(timezone.utc).date()

    generated = datetime.fromisoformat(
        result["generated_at_utc"]
    ).date()

    if generated != today:

        return {
            "notifications": [{
                "type": "STALE_NOTIFICATIONS",
                "title": "Notifications unavailable",
                "message": "Notification data requires refreshing."
            }],
            "operational_warning": False
        }

    return result


def get_pipeline_status():

    return read_json(
        LIVE_DIR / "pipeline_status.json"
    )
def get_live_spatial_data(service, model_id):

    prediction = get_live_prediction(model_id)

    result = service.spatial_data.copy()

    result["date"] = prediction["date"]

    result["ml_hazard_score"] = (
        prediction["hazard_score"]
    )

    result["composite_hazard_index"] = (
        result["static_susceptibility_index"]
        * prediction["hazard_score"]
    )

    result["composite_hazard_level"] = (
        result["composite_hazard_index"]
        .apply(classify_hazard)
    )

    result["hazard_color"] = (
        result["composite_hazard_level"]
        .map(HAZARD_COLORS)
        .fillna("#9ca3af")
    )

    result["hazard_rank"] = (
        result["composite_hazard_index"]
        .rank(method="min", ascending=False)
    )

    result["model_name"] = prediction["model_name"]

    result["prediction_period"] = (
        "Recent Data - "
        + prediction["data_freshness"]
    )

    result["observation_cutoff_date"] = (
        prediction["observation_cutoff_date"]
    )

    result["data_freshness"] = (
        prediction["data_freshness"]
    )

    return result


# =====================================================
# LIVE GEOJSON MAP
# =====================================================

def get_live_map(service, model_id):

    result = get_live_spatial_data(
        service, model_id
    )

    columns = [
        "spatial_unit_id",
        "village_name",
        "date",
        "static_susceptibility_index",
        "ml_hazard_score",
        "composite_hazard_index",
        "composite_hazard_level",
        "hazard_color",
        "mapping_status",
        "model_name",
        "prediction_period",
        "observation_cutoff_date",
        "data_freshness",
        "geometry"
    ]

    result = result.to_crs(epsg=4326)

    return json.loads(
        result[columns].to_json(na="null")
    )


# =====================================================
# LIVE VILLAGE HAZARD RANKINGS
# =====================================================

def get_live_villages(service, model_id):

    result = get_live_spatial_data(
        service, model_id
    )

    result = result.sort_values(
        "composite_hazard_index",
        ascending=False,
        na_position="last"
    )

    columns = [
        "spatial_unit_id",
        "village_name",
        "village_lgd_code",
        "static_susceptibility_index",
        "ml_hazard_score",
        "composite_hazard_index",
        "composite_hazard_level",
        "hazard_rank",
        "mapping_status"
    ]

    return json.loads(
        pd.DataFrame(result[columns])
        .to_json(orient="records")
    )


# =====================================================
# LIVE HAZARD DISTRIBUTION
# =====================================================

def get_live_summary(service, model_id):

    result = get_live_spatial_data(
        service, model_id
    )

    distribution = (
        result["composite_hazard_level"]
        .fillna("Unknown")
        .value_counts()
        .to_dict()
    )

    return {
        "total_spatial_units": len(result),

        "valid_assessments": int(
            result["composite_hazard_index"]
            .notna().sum()
        ),

        "hazard_distribution": distribution
    }