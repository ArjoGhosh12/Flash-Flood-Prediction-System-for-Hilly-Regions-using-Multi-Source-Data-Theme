
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = (
    BASE_DIR / "outputs/ml/evaluation"
)

OUTPUT_DIR = (
    BASE_DIR / "outputs/ml/comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODELS = [

    "logistic_regression",

    "random_forest",

    "xgboost"

]


# ==========================================================
# 2. LOAD MODEL METRICS
# ==========================================================

records = []

prediction_data = {}

reference = None

for model in MODELS:

    metrics_path = (
        EVALUATION_DIR / model / "metrics.json"
    )

    predictions_path = (
        EVALUATION_DIR
        / model
        / "test_predictions.csv"
    )

    if not metrics_path.exists():

        raise FileNotFoundError(metrics_path)

    with open(
        metrics_path,
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    records.append(metrics)

    predictions = pd.read_csv(
        predictions_path
    )

    predictions["date"] = pd.to_datetime(
        predictions["date"]
    )

    predictions = predictions.sort_values(
        "date"
    ).reset_index(drop=True)

    if predictions["date"].duplicated().any():

        raise ValueError(
            f"Duplicate prediction dates: {model}"
        )

    current = predictions[[
        "date",
        "actual_label"
    ]]

    if reference is None:

        reference = current.copy()

    elif not reference.equals(current):

        raise ValueError(
            "Models have different test samples."
        )

    prediction_data[model] = predictions


comparison = pd.DataFrame(records)


# ==========================================================
# 3. EXPORT COMPARISON TABLE
# ==========================================================

metric_columns = [

    "model",

    "accuracy",

    "balanced_accuracy",

    "precision",

    "recall",

    "f1_score",

    "roc_auc",

    "average_precision",

    "false_positive_rate",

    "true_positive",

    "true_negative",

    "false_positive",

    "false_negative"

]

comparison = comparison[metric_columns]

comparison.to_csv(

    OUTPUT_DIR / "model_comparison.csv",

    index=False

)

print("\nMODEL COMPARISON")

print(comparison.to_string(index=False))


# ==========================================================
# 4. METRIC COMPARISON CHART
# ==========================================================

plot_metrics = [

    "balanced_accuracy",

    "precision",

    "recall",

    "f1_score",

    "roc_auc",

    "average_precision"

]

ax = comparison.set_index(
    "model"
)[plot_metrics].T.plot(

    kind="bar",

    figsize=(14, 8),

    width=0.8

)

ax.set_title(
    "Flash Flood Model Performance Comparison"
)

ax.set_ylabel("Metric score")

ax.set_ylim(0, 1.05)

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "model_metrics_comparison.png",

    dpi=300

)

plt.close()


# ==========================================================
# 5. COMBINED ROC CURVE
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 7))

for model, predictions in prediction_data.items():

    fpr, tpr, _ = roc_curve(

        predictions["actual_label"],

        predictions["flood_score"]

    )

    ax.plot(

        fpr,

        tpr,

        label=model.replace("_", " ").title()

    )

ax.plot(

    [0, 1],

    [0, 1],

    "--",

    color="gray"

)

ax.set_xlabel("False Positive Rate")

ax.set_ylabel("True Positive Rate")

ax.set_title("Combined ROC Curves")

ax.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "combined_roc_curves.png",

    dpi=300

)

plt.close()


# ==========================================================
# 6. COMBINED PRECISION-RECALL CURVE
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 7))

for model, predictions in prediction_data.items():

    precision, recall, _ = precision_recall_curve(

        predictions["actual_label"],

        predictions["flood_score"]

    )

    ax.plot(

        recall,

        precision,

        label=model.replace("_", " ").title()

    )

ax.axhline(

    reference["actual_label"].mean(),

    linestyle="--",

    color="gray",

    label="No-skill baseline"

)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title("Combined Precision-Recall Curves")

ax.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "combined_pr_curves.png",

    dpi=300

)

plt.close()


# ==========================================================
# 7. FALSE ALARM AND MISSED EVENT COMPARISON
# ==========================================================

ax = comparison.set_index(
    "model"
)[[

    "false_positive",

    "false_negative"

]].plot(

    kind="bar",

    figsize=(10, 6)

)

ax.set_title(
    "Assumed False Alarms and Missed Events"
)

ax.set_ylabel("Number of observations")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "prediction_errors.png",

    dpi=300

)

plt.close()


# ==========================================================
# 8. FLOOD EVENT PREDICTION COMPARISON
# ==========================================================

event_comparison = reference[
    reference["actual_label"].eq(1)
].copy()

for model, predictions in prediction_data.items():

    subset = predictions.loc[

        predictions["actual_label"].eq(1),

        [
            "date",
            "flood_score",
            "predicted_label"
        ]

    ].rename(columns={

        "flood_score":
            f"{model}_score",

        "predicted_label":
            f"{model}_prediction"

    })

    event_comparison = event_comparison.merge(

        subset,

        on="date",

        how="left",

        validate="one_to_one"

    )

event_comparison.to_csv(

    OUTPUT_DIR / "flood_event_comparison.csv",

    index=False

)

print("\nFlood event comparison:")

print(event_comparison.to_string(index=False))


# ==========================================================
# 9. ALWAYS-NEGATIVE BASELINE
# ==========================================================

baseline = {

    "model": "Always Negative",

    "accuracy": float(
        reference["actual_label"].eq(0).mean()
    ),

    "balanced_accuracy": 0.5,

    "recall": 0.0,

    "precision": 0.0,

    "f1_score": 0.0,

    "roc_auc": 0.5,

    "average_precision": float(
        reference["actual_label"].mean()
    )

}

pd.DataFrame([baseline]).to_csv(

    OUTPUT_DIR / "naive_baseline.csv",

    index=False

)

print("\nAlways-negative baseline:")

print(baseline)


# ==========================================================
# 10. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 65)

print("MODEL COMPARISON COMPLETED")

print("=" * 65)

print("\nResults sorted by average precision:")

print(

    comparison.sort_values(

        "average_precision",

        ascending=False

    ).to_string(index=False)

)

print(
    "\nThis ranking is descriptive only."
)

print(
    "Do not select or tune a final model using "
    "this test set."
)

print(
    "The test set contains very few positive "
    "events and assumed non-event labels."
)

print("\nOutput directory:", OUTPUT_DIR)
