
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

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
    roc_curve,
    precision_recall_curve
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/ml"

MODEL_DIR = BASE_DIR / "models"

EVALUATION_DIR = (
    BASE_DIR / "outputs/ml/evaluation"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. LOAD ML DATASETS
# ==========================================================

def load_ml_data():

    with open(
        DATA_DIR / "ml_configuration.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    features = config["features"]

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )[features]

    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv"
    )[features]

    y_train = pd.read_csv(
        DATA_DIR / "y_train.csv"
    )["target"]

    y_test = pd.read_csv(
        DATA_DIR / "y_test.csv"
    )["target"]

    metadata = pd.read_csv(
        DATA_DIR / "test_metadata.csv"
    )

    for target in [y_train, y_test]:

        if set(target.unique()) != {0, 1}:

            raise ValueError(
                "Both binary classes are required."
            )

    if len(X_train) != len(y_train):
        raise ValueError("Training length mismatch.")

    if len(X_test) != len(y_test):
        raise ValueError("Testing length mismatch.")

    if len(metadata) != len(X_test):
        raise ValueError("Metadata length mismatch.")

    if X_train.isna().all().any():

        raise ValueError(
            "Completely missing training feature."
        )

    if not np.array_equal(
        metadata["provisional_label"].to_numpy(),
        y_test.to_numpy()
    ):
        raise ValueError("Test label alignment mismatch.")

    print("Training shape:", X_train.shape)

    print("Testing shape:", X_test.shape)

    print("\nTraining distribution:")

    print(y_train.value_counts())

    print("\nTesting distribution:")

    print(y_test.value_counts())

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata,
        config
    )


# ==========================================================
# 3. TRAIN AND EVALUATE MODEL
# ==========================================================

def train_and_evaluate(
    model,
    model_name,
    model_slug,
    data,
    threshold=0.5
):

    (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata,
        config
    ) = data

    output_dir = EVALUATION_DIR / model_slug

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\nTraining {model_name}...")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    scores = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        scores >= threshold
    ).astype(int)


    # ======================================================
    # 4. CALCULATE METRICS
    # ======================================================

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {

        "model": model_name,

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_test, predictions
            )
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, scores)
        ),

        "average_precision": float(
            average_precision_score(
                y_test, scores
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

        "threshold": threshold,

        "test_positive_count": int(
            y_test.eq(1).sum()
        ),

        "label_mode":
            "experimental_assumed_non_events"

    }


    # ======================================================
    # 5. CLASSIFICATION REPORT
    # ======================================================

    report = classification_report(

        y_test,

        predictions,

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
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)


    # ======================================================
    # 6. CONFUSION MATRIX
    # ======================================================

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(

        y_test,

        predictions,

        labels=[0, 1],

        display_labels=[
            "Assumed non-flood",
            "Flood"
        ],

        cmap="Blues",

        ax=ax

    )

    ax.set_title(
        f"{model_name} - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.close()


    # ======================================================
    # 7. ROC CURVE
    # ======================================================

    fpr, tpr, _ = roc_curve(
        y_test,
        scores
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {metrics['roc_auc']:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(f"{model_name} - ROC Curve")

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=300
    )

    plt.close()


    # ======================================================
    # 8. PRECISION-RECALL CURVE
    # ======================================================

    precision, recall, _ = precision_recall_curve(
        y_test,
        scores
    )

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

        y_test.mean(),

        linestyle="--",

        color="gray",

        label="No-skill baseline"

    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        f"{model_name} - Precision Recall Curve"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir / "precision_recall_curve.png",
        dpi=300
    )

    plt.close()


    # ======================================================
    # 9. FEATURE IMPORTANCE
    # ======================================================

    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):

        importance = pd.DataFrame({

            "feature": config["features"],

            "importance":
                classifier.feature_importances_

        }).sort_values(

            "importance",

            ascending=False

        )

        importance.to_csv(
            output_dir / "feature_importance.csv",
            index=False
        )

        plot_data = importance.sort_values(
            "importance"
        )

        fig, ax = plt.subplots(figsize=(11, 7))

        ax.barh(

            plot_data["feature"].str.replace(
                "forecast_", ""
            ),

            plot_data["importance"]

        )

        ax.set_title(
            f"{model_name} - Feature Importance"
        )

        ax.set_xlabel("Model-specific importance")

        plt.tight_layout()

        plt.savefig(
            output_dir / "feature_importance.png",
            dpi=300
        )

        plt.close()


    # ======================================================
    # 10. SAVE TEST PREDICTIONS
    # ======================================================

    results = metadata.copy()

    results["actual_label"] = y_test.to_numpy()

    results["flood_score"] = scores

    results["predicted_label"] = predictions

    results["correct_prediction"] = (

        results["actual_label"]
        == results["predicted_label"]

    )

    results.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    flood_events = results[
        results["actual_label"].eq(1)
    ]

    flood_events.to_csv(
        output_dir / "flood_event_predictions.csv",
        index=False
    )


    # ======================================================
    # 11. SAVE METRICS
    # ======================================================

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )


    # ======================================================
    # 12. SAVE COMPLETE MODEL PIPELINE
    # ======================================================

    artifact = {

        "model": model,

        "model_name": model_name,

        "features": config["features"],

        "threshold": threshold,

        "forecast_horizon_days": 1,

        "label_mode":
            "experimental_assumed_non_events",

        "training_configuration": config

    }

    joblib.dump(

        artifact,

        MODEL_DIR / f"{model_slug}.joblib"

    )


    # ======================================================
    # 13. FINAL SUMMARY
    # ======================================================

    print("\nEvaluation metrics:")

    for key, value in metrics.items():

        print(f"{key}: {value}")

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

    print("\nModel saved:", model_slug)

    print("Evaluation directory:", output_dir)

    return metrics
