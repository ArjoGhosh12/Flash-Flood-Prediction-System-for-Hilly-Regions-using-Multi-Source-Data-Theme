
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/ml"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = (
    BASE_DIR
    / "outputs/ml/evaluation/logistic_regression"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

DECISION_THRESHOLD = 0.50


# ==========================================================
# 2. LOAD TRAINING AND TESTING DATA
# ==========================================================

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv"
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["target"]

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
)["target"]

test_metadata = pd.read_csv(
    DATA_DIR / "test_metadata.csv"
)

with open(

    DATA_DIR / "ml_configuration.json",

    "r",

    encoding="utf-8"

) as file:

    config = json.load(file)

FEATURES = config["features"]

X_train = X_train[FEATURES]

X_test = X_test[FEATURES]

if len(X_train) != len(y_train):
    raise ValueError("Training length mismatch.")

if len(X_test) != len(y_test):
    raise ValueError("Testing length mismatch.")

if len(X_test) != len(test_metadata):
    raise ValueError("Test metadata length mismatch.")

if y_train.nunique() != 2:
    raise ValueError("Training requires both classes.")

if y_test.nunique() != 2:
    raise ValueError("Testing requires both classes.")

if X_train.isna().all().any():
    raise ValueError("Completely missing training feature.")

print("X_train:", X_train.shape)

print("X_test:", X_test.shape)

print("\nTraining class distribution:")

print(y_train.value_counts())

print("\nTesting class distribution:")

print(y_test.value_counts())


# ==========================================================
# 3. BUILD MACHINE LEARNING PIPELINE
# ==========================================================

model = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "scaler",

        StandardScaler()
    ),

    (
        "classifier",

        LogisticRegression(

            C=0.1,

            penalty="l2",

            class_weight="balanced",

            solver="lbfgs",

            max_iter=2000,

            random_state=RANDOM_STATE

        )
    )

])


# ==========================================================
# 4. TRAIN MODEL
# ==========================================================

print("\nTraining Logistic Regression...")

model.fit(
    X_train,
    y_train
)

print("Model training completed.")


# ==========================================================
# 5. GENERATE PREDICTIONS
# ==========================================================

y_score = model.predict_proba(
    X_test
)[:, 1]

y_pred = (

    y_score >= DECISION_THRESHOLD

).astype(int)


# ==========================================================
# 6. EVALUATE MODEL
# ==========================================================

tn, fp, fn, tp = confusion_matrix(

    y_test,

    y_pred,

    labels=[0, 1]

).ravel()

metrics = {

    "model": "Logistic Regression",

    "accuracy": float(
        accuracy_score(y_test, y_pred)
    ),

    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, y_pred)
    ),

    "precision": float(
        precision_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "f1_score": float(
        f1_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(y_test, y_score)
    ),

    "average_precision": float(
        average_precision_score(
            y_test,
            y_score
        )
    ),

    "specificity": float(
        tn / (tn + fp)
    ),

    "false_positive_rate": float(
        fp / (fp + tn)
    ),

    "true_positive": int(tp),

    "true_negative": int(tn),

    "false_positive": int(fp),

    "false_negative": int(fn),

    "threshold": DECISION_THRESHOLD,

    "test_positive_count": int(
        y_test.eq(1).sum()
    ),

    "label_mode":
        "experimental_assumed_non_events"

}

print("\nMODEL EVALUATION")

for key, value in metrics.items():

    print(f"{key}: {value}")


# ==========================================================
# 7. CLASSIFICATION REPORT
# ==========================================================

report = classification_report(

    y_test,

    y_pred,

    labels=[0, 1],

    target_names=[
        "Assumed non-flood",
        "Flood"
    ],

    zero_division=0

)

print("\nClassification report:")

print(report)

with open(

    OUTPUT_DIR / "classification_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(report)


# ==========================================================
# 8. CONFUSION MATRIX
# ==========================================================

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(

    y_test,

    y_pred,

    labels=[0, 1],

    display_labels=[
        "Assumed non-flood",
        "Flood"
    ],

    cmap="Blues",

    ax=ax

)

ax.set_title(
    "Logistic Regression - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "confusion_matrix.png",

    dpi=300

)

plt.close()


# ==========================================================
# 9. ROC CURVE
# ==========================================================

fpr, tpr, _ = roc_curve(
    y_test,
    y_score
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(

    fpr,

    tpr,

    label=f"ROC-AUC = {metrics['roc_auc']:.4f}"

)

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray"

)

ax.set_xlabel("False Positive Rate")

ax.set_ylabel("True Positive Rate")

ax.set_title(
    "Logistic Regression - ROC Curve"
)

ax.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "roc_curve.png",

    dpi=300

)

plt.close()


# ==========================================================
# 10. PRECISION-RECALL CURVE
# ==========================================================

precision, recall, _ = precision_recall_curve(

    y_test,

    y_score

)

baseline = y_test.mean()

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(

    recall,

    precision,

    label=(
        f"AP = "
        f"{metrics['average_precision']:.4f}"
    )

)

ax.axhline(

    baseline,

    linestyle="--",

    color="gray",

    label=f"Baseline = {baseline:.4f}"

)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title(
    "Logistic Regression - Precision Recall Curve"
)

ax.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "precision_recall_curve.png",

    dpi=300

)

plt.close()


# ==========================================================
# 11. MODEL COEFFICIENTS
# ==========================================================

coefficients = model.named_steps[

    "classifier"

].coef_[0]

importance = pd.DataFrame({

    "feature": FEATURES,

    "coefficient": coefficients,

    "absolute_coefficient":
        np.abs(coefficients)

}).sort_values(

    "absolute_coefficient",

    ascending=False

)

importance.to_csv(

    OUTPUT_DIR / "feature_coefficients.csv",

    index=False

)

plot_data = importance.sort_values(
    "coefficient"
)

colors = [

    "#e74c3c" if value > 0 else "#3498db"

    for value in plot_data["coefficient"]

]

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(

    plot_data["feature"],

    plot_data["coefficient"],

    color=colors

)

ax.axvline(0, color="black")

ax.set_xlabel("Standardized coefficient")

ax.set_title(
    "Logistic Regression Feature Coefficients"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "feature_coefficients.png",

    dpi=300

)

plt.close()


# ==========================================================
# 12. SAVE TEST PREDICTIONS
# ==========================================================

predictions = test_metadata.copy()

predictions["actual_label"] = (
    y_test.to_numpy()
)

predictions["flood_score"] = y_score

predictions["predicted_label"] = y_pred

predictions["correct_prediction"] = (

    predictions["actual_label"]

    == predictions["predicted_label"]

)

predictions.to_csv(

    OUTPUT_DIR / "test_predictions.csv",

    index=False

)

flood_events = predictions[

    predictions["actual_label"].eq(1)

]

flood_events.to_csv(

    OUTPUT_DIR / "flood_event_predictions.csv",

    index=False

)

print("\nActual flood event predictions:")

print(

    flood_events[[

        "date",

        "episode_id",

        "actual_label",

        "flood_score",

        "predicted_label"

    ]].to_string(index=False)

)


# ==========================================================
# 13. SAVE EVALUATION METRICS
# ==========================================================

with open(

    OUTPUT_DIR / "metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

pd.DataFrame([metrics]).to_csv(

    OUTPUT_DIR / "metrics.csv",

    index=False

)


# ==========================================================
# 14. SAVE TRAINED MODEL
# ==========================================================

artifact = {

    "model": model,

    "features": FEATURES,

    "threshold": DECISION_THRESHOLD,

    "model_name": "Logistic Regression",

    "forecast_horizon_days": 1,

    "label_mode":
        "experimental_assumed_non_events",

    "training_configuration": config

}

joblib.dump(

    artifact,

    MODEL_DIR / "logistic_regression.joblib"

)

print("\nModel saved successfully.")

print(
    MODEL_DIR / "logistic_regression.joblib"
)

print("\nLogistic Regression training completed.")
