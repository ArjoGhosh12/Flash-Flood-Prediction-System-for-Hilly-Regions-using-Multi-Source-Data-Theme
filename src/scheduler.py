import sys
import json
import logging
import subprocess

from pathlib import Path
from datetime import datetime, timezone

from apscheduler.schedulers.blocking import BlockingScheduler

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs/live"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,

    format="%(asctime)s | %(levelname)s | %(message)s",

    handlers=[
        logging.StreamHandler(),

        logging.FileHandler(
            OUTPUT_DIR / "scheduler.log",
            encoding="utf-8"
        )
    ]
)

logger = logging.getLogger("FloodWatch")

PIPELINE = [
    "live_environmental_ingestion.py",
    "validate_live_environmental_data.py",
    "live_feature_engineering.py",
    "live_ml_inference.py",
    "weather_forecast.py",
    "alert_engine.py"
]


def write_status(status):

    path = OUTPUT_DIR / "pipeline_status.json"

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(status, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)


def run_pipeline():

    logger.info("Starting FloodWatch pipeline.")

    status = {
        "started_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "status": "running",

        "completed_steps": [],

        "failed_steps": []
    }

    write_status(status)

    ml_pipeline_failed = False

    for script in PIPELINE:

        # Weather forecasts can still run if ML ingestion fails.
        if ml_pipeline_failed and script not in [
            "weather_forecast.py",
            "alert_engine.py"
        ]:
            continue

        logger.info("Executing %s", script)

        try:

            result = subprocess.run(
                [
                    sys.executable,
                    str(BASE_DIR / "src" / script)
                ],

                cwd=str(BASE_DIR),

                capture_output=True,

                text=True,

                encoding="utf-8",

                errors="replace",

                timeout=1800
            )

            if result.stdout:
                logger.info(result.stdout)

            if result.stderr:
                logger.warning(result.stderr)

            if result.returncode != 0:

                raise RuntimeError(
                    f"Exit code: {result.returncode}"
                )

            status["completed_steps"].append(script)

        except Exception as error:

            logger.error("%s failed: %s", script, error)

            status["failed_steps"].append({
                "script": script,
                "error": str(error)
            })

            if script in PIPELINE[:4]:
                ml_pipeline_failed = True

        write_status(status)

    status["status"] = (
        "partial_failure"
        if status["failed_steps"]
        else "success"
    )

    status["finished_at_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    write_status(status)

    logger.info(
        "Pipeline finished: %s",
        status["status"]
    )


if __name__ == "__main__":

    scheduler = BlockingScheduler(
        timezone="UTC"
    )

    scheduler.add_job(
        run_pipeline,

        trigger="interval",

        hours=6,

        id="floodwatch_refresh",

        max_instances=1,

        coalesce=True,

        next_run_time=datetime.now(timezone.utc)
    )

    logger.info(
        "Scheduler started. Refresh interval: 6 hours."
    )

    try:
        scheduler.start()

    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")