import json
import math

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs/live"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(filename):

    path = OUTPUT_DIR / filename

    if not path.exists():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def generate_alerts():

    predictions = load_json(
        "latest_ml_predictions.json"
    ) or []

    pipeline = load_json(
        "pipeline_status.json"
    ) or {}

    now = datetime.now(timezone.utc)

    notifications = []

    failed_ml_steps = {
        "live_environmental_ingestion.py",
        "validate_live_environmental_data.py",
        "live_feature_engineering.py",
        "live_ml_inference.py"
    }

    ml_failed = any(
        item["script"] in failed_ml_steps
        for item in pipeline.get("failed_steps", [])
    )

    if ml_failed:

        notifications.append({
            "type": "PIPELINE_FAILURE",
            "severity": "warning",
            "title": "Environmental pipeline failure",
            "message": (
                "Latest ML refresh failed. "
                "Current threshold notifications suppressed."
            )
        })

    elif not predictions:

        notifications.append({
            "type": "DATA_UNAVAILABLE",
            "severity": "warning",
            "title": "Assessment unavailable",
            "message": "No ML assessments are available."
        })

    else:

        for prediction in predictions:

            cutoff = datetime.fromisoformat(
                prediction["observation_cutoff_date"]
            ).date()

            age_days = (now.date() - cutoff).days

            model = prediction["model_name"]

            score = float(prediction["hazard_score"])

            threshold = float(
                prediction["decision_threshold"]
            )

            if (
                not math.isfinite(score)
                or not 0 <= score <= 1
                or not 0 <= threshold <= 1
            ):
                notifications.append({
                    "type": "INVALID_SCORE",
                    "severity": "warning",
                    "title": "Invalid model assessment",
                    "message": f"{model}: invalid score."
                })

                continue

            if age_days > 2 or age_days < 0:

                notifications.append({
                    "type": "STALE_DATA",
                    "severity": "warning",
                    "model": model,
                    "title": "Delayed environmental observations",
                    "message": (
                        f"{model}: observations are "
                        f"{age_days} days old. "
                        "Current notifications suppressed."
                    )
                })

                continue

            if prediction["date"] != now.date().isoformat():

                notifications.append({
                    "type": "ASSESSMENT_DATE_MISMATCH",
                    "severity": "warning",
                    "model": model,
                    "title": "Assessment date mismatch",
                    "message": (
                        f"Assessment date: {prediction['date']}. "
                        "Not a current-day assessment."
                    )
                })

                continue

            if score >= threshold:

                notifications.append({
                    "type": "MODEL_THRESHOLD_EXCEEDED",
                    "severity": "experimental",
                    "model": model,
                    "title": "Experimental hazard indicator",
                    "message": (
                        f"{model} produced a score "
                        f"of {score:.4f}, exceeding "
                        f"its threshold of {threshold:.2f}. "
                        "Not an official flood warning."
                    )
                })

    if not notifications:

        notifications.append({
            "type": "STATUS",
            "severity": "info",
            "title": "No model threshold exceedance",
            "message": (
                "No experimental threshold was exceeded. "
                "This does not establish flood safety."
            )
        })

    output = {
        "district": "Chamoli",

        "generated_at_utc": now.isoformat(),

        "operational_warning": False,

        "notification_count": len(notifications),

        "notifications": notifications
    }

    path = OUTPUT_DIR / "latest_alerts.json"

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)

    print(json.dumps(output, indent=4))

    print("\nNotifications generated successfully.")


if __name__ == "__main__":

    generate_alerts()