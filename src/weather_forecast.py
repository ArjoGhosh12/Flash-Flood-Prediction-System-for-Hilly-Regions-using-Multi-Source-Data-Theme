import json
import requests

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs/live"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://api.open-meteo.com/v1/forecast"

LOCATIONS = [
    {
        "name": "Chamoli",
        "latitude": 30.405,
        "longitude": 79.320
    },
    {
        "name": "Joshimath",
        "latitude": 30.555,
        "longitude": 79.565
    },
    {
        "name": "Gopeshwar",
        "latitude": 30.408,
        "longitude": 79.321
    },
    {
        "name": "Tharali",
        "latitude": 30.067,
        "longitude": 79.490
    },
    {
        "name": "Badrinath",
        "latitude": 30.743,
        "longitude": 79.493
    }
]


# =====================================================
# 1. FETCH WEATHER FORECAST
# =====================================================

def fetch_forecast(location):

    params = {
        "latitude": location["latitude"],

        "longitude": location["longitude"],

        "daily": ",".join([
            "precipitation_sum",
            "rain_sum",
            "precipitation_probability_max",
            "temperature_2m_max",
            "temperature_2m_min",
            "wind_speed_10m_max",
            "weather_code"
        ]),

        "timezone": "Asia/Kolkata",

        "forecast_days": 7
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    return {
        "location": location["name"],
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "timezone": data["timezone"],
        "daily_units": data["daily_units"],
        "daily": data["daily"]
    }


# =====================================================
# 2. COLLECT FORECASTS
# =====================================================

def run_forecast():

    forecasts = []
    errors = []

    for location in LOCATIONS:

        try:

            forecast = fetch_forecast(location)

            forecasts.append(forecast)

            print("Retrieved:", location["name"])

        except Exception as error:

            errors.append({
                "location": location["name"],
                "error": str(error)
            })

            print(
                "Failed:",
                location["name"],
                error
            )

    if not forecasts:
        raise RuntimeError(
            "Weather forecast retrieval failed."
        )

    output = {
        "source": "Open-Meteo",

        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "forecast_days": 7,

        "spatial_scale": "sampled_locations",

        "forecasts": forecasts,

        "errors": errors
    }

    path = OUTPUT_DIR / "weather_forecast.json"

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8"
    )

    temporary_path.replace(path)

    print("\nWeather forecast retrieval completed.")


if __name__ == "__main__":

    run_forecast()