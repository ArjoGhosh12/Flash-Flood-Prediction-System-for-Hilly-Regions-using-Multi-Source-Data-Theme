import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs/live"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_PATH = (
    BASE_DIR / "data/processed/live"
    / "live_advanced_features.csv"
)

MODEL_PATHS = {
    "logistic_regression":
        MODEL_DIR / "logistic_regression.joblib",

    "random_forest":
        MODEL_DIR / "random_forest.joblib",

    "xgboost":
        MODEL_DIR / "xgboost.joblib"
}

MAX_OBSERVATION_AGE = 2


# =====================================================
# 1. HAZARD CLASSIFICATION
# =====================================================

def classify_hazard(score):

    if score < 0.20:
        return "Very Low"

    if score < 0.40:
        return "Low"

    if score < 0.60:
        return "Moderate"

    if score < 0.80:
        return "High"

    return "Very High"


# =====================================================
# 2. ML INFERENCE
# =====================================================

def run_inference():

    df = pd.read_csv(FEATURE_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df["observation_cutoff_date"] = pd.to_datetime(
        df["observation_cutoff_date"]
    )

    ready = df.loc[
        df["inference_ready"]
        .astype(str)
        .str.lower()
        .eq("true")
    ].sort_values("date")

    if ready.empty:
        raise RuntimeError(
            "No inference-ready observations."
        )

    latest = ready.tail(1).copy()

    target_date = latest["date"].iloc[0]

    cutoff = latest[
        "observation_cutoff_date"
    ].iloc[0]

    today = pd.Timestamp(
        datetime.now(timezone.utc).date()
    )

    age_days = int((today - cutoff).days)

    freshness = (
        "Recent"
        if 0 <= age_days <= MAX_OBSERVATION_AGE
        else "Stale"
    )

    results = []

    for model_id, path in MODEL_PATHS.items():

        if not path.exists():
            print("Model unavailable:", model_id)
            continue

        artifact = joblib.load(path)

        model = artifact["model"]

        feature_names = artifact["features"]

        threshold = float(
            artifact["threshold"]
        )

        X = latest[feature_names].apply(
            pd.to_numeric,
            errors="coerce"
        )

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            print("Invalid features:", model_id)
            continue

        positive_index = list(
            model.classes_
        ).index(1)

        score = float(
            model.predict_proba(X)[0, positive_index]
        )

        if not np.isfinite(score) or not 0 <= score <= 1:
            continue

        result = {
            "district": "Chamoli",

            "date":
                target_date.strftime("%Y-%m-%d"),

            "observation_cutoff_date":
                cutoff.strftime("%Y-%m-%d"),

            "generated_at_utc":
                datetime.now(timezone.utc).isoformat(),

            "model_id": model_id,

            "model_name":
                artifact["model_name"],

            "hazard_score": score,

            "hazard_level":
                classify_hazard(score),

            "predicted_label":
                int(score >= threshold),

            "decision_threshold": threshold,

            "observation_age_days": age_days,

            "data_freshness": freshness,

            "assessment_type":
                "experimental_recent_data_assessment",

            "operational_warning": False
        }

        results.append(result)

        print(
            f"{model_id}: "
            f"{score:.4f} | "
            f"{result['hazard_level']} | "
            f"{freshness}"
        )

    if not results:
        raise RuntimeError(
            "No model predictions generated."
        )

    # =================================================
    # 3. SAVE PREDICTIONS
    # =================================================

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "latest_ml_predictions.csv",
        index=False
    )

    output_path = (
        OUTPUT_DIR / "latest_ml_predictions.json"
    )

    temporary_path = output_path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    temporary_path.replace(output_path)

    print("\nAssessment date:", target_date.date())

    print("Observation age:", age_days, "days")

    print("Data freshness:", freshness)

    print("\nLive ML inference completed.")


if __name__ == "__main__":

    run_inference()