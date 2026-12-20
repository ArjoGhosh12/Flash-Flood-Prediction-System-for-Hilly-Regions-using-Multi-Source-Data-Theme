
import numpy as np
import pandas as pd
import json

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = (
    BASE_DIR
    / "data/integrated/historical/features"
)

INPUT_PATH = (
    FEATURE_DIR
    / "chamoli_historical_advanced_features.csv"
)

MANIFEST_PATH = (
    FEATURE_DIR
    / "historical_feature_manifest.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/ml"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_END_DATE = pd.Timestamp("2019-12-31")

TEST_START_DATE = (
    TRAIN_END_DATE + pd.Timedelta(days=31)
)

TARGET = "provisional_label"

MIN_COMPLETENESS = 0.60

RANDOM_STATE = 42


# ==========================================================
# 2. LOAD DATASETS
# ==========================================================

df = pd.read_csv(INPUT_PATH)

manifest = pd.read_csv(MANIFEST_PATH)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

all_features = manifest.loc[

    manifest["role"].eq("predictor"),

    "feature"

].tolist()

print("Original dataset:", df.shape)

print("Candidate predictors:", len(all_features))


# ==========================================================
# 3. SELECT INITIAL PHYSICAL PREDICTORS
# ==========================================================

# Restrict model complexity because there are
# very few positive flood episodes.

selected_features = [

    "forecast_rainfall_daily_mm",

    "forecast_rainfall_spatial_max_mm",

    "forecast_rainfall_sum_3d",

    "forecast_rainfall_sum_7d",

    "forecast_soil_moisture_daily",

    "forecast_soil_moisture_mean_7d",

    "forecast_antecedent_precipitation_index",

    "forecast_rainfall_3d_soil_interaction"

]

for feature in selected_features:

    if feature not in all_features:

        raise ValueError(
            f"Feature missing from manifest: {feature}"
        )

    if feature not in df.columns:

        raise ValueError(
            f"Feature missing from dataset: {feature}"
        )


# ==========================================================
# 4. VALIDATE TARGET LABELS
# ==========================================================

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="raise"
)

invalid = (
    df[TARGET].notna()
    & ~df[TARGET].isin([0, 1])
)

if invalid.any():

    raise ValueError("Invalid target labels.")


# ==========================================================
# 5. CLEAN SELECTED PREDICTORS
# ==========================================================

for feature in selected_features:

    df[feature] = pd.to_numeric(

        df[feature],

        errors="coerce"

    ).replace(

        [np.inf, -np.inf],

        np.nan

    )

df["selected_feature_completeness"] = (

    df[selected_features]
    .notna()
    .mean(axis=1)

)


# ==========================================================
# 6. REMOVE UNKNOWN LABELS
# ==========================================================

labelled = df[
    df[TARGET].notna()
].copy()

labelled[TARGET] = labelled[TARGET].astype(int)

print("\nLabelled observations:", len(labelled))

print("\nOriginal class distribution:")

print(
    labelled[TARGET].value_counts()
)


# ==========================================================
# 7. DATA QUALITY FILTERING
# ==========================================================

quality_mask = (

    labelled["selected_feature_completeness"]
    .ge(MIN_COMPLETENESS)

    & labelled["forecast_rainfall_daily_mm"]
    .notna()

)

eligible = labelled[
    quality_mask
].copy()

removed = labelled[
    ~quality_mask
].copy()

removed.to_csv(

    OUTPUT_DIR / "excluded_low_quality_samples.csv",

    index=False

)

removed_positives = removed[
    removed[TARGET].eq(1)
]

print(
    "\nRemoved low-quality samples:",
    len(removed)
)

print(
    "Removed positive samples:",
    len(removed_positives)
)

if not removed_positives.empty:

    print("\nWARNING: Positive samples removed:")

    print(
        removed_positives[
            [
                "date",
                "episode_id",
                "selected_feature_completeness"
            ]
        ].to_string(index=False)
    )


# ==========================================================
# 8. CHRONOLOGICAL SPLITTING
# ==========================================================

train = eligible[

    eligible["date"] <= TRAIN_END_DATE

].copy()

test = eligible[

    eligible["date"] >= TEST_START_DATE

].copy()

gap = eligible[

    (eligible["date"] > TRAIN_END_DATE)

    & (eligible["date"] < TEST_START_DATE)

].copy()

gap.to_csv(

    OUTPUT_DIR / "temporal_gap_samples.csv",

    index=False

)

if train.empty or test.empty:

    raise ValueError(
        "Training or testing dataset is empty."
    )


# ==========================================================
# 9. CHECK EVENT OVERLAP
# ==========================================================

train_episodes = set(

    train.loc[
        train[TARGET].eq(1),
        "episode_id"
    ].dropna().astype(str)

) - {""}

test_episodes = set(

    test.loc[
        test[TARGET].eq(1),
        "episode_id"
    ].dropna().astype(str)

) - {""}

overlap = train_episodes.intersection(
    test_episodes
)

if overlap:

    raise ValueError(
        f"Overlapping flood episodes: {overlap}"
    )


# ==========================================================
# 10. CREATE FEATURE MATRICES
# ==========================================================

X_train = train[selected_features].copy()

X_test = test[selected_features].copy()

y_train = train[TARGET].copy()

y_test = test[TARGET].copy()

y_train.name = "target"

y_test.name = "target"


# ==========================================================
# 11. CHECK TRAINING FEATURE AVAILABILITY
# ==========================================================

empty_features = X_train.columns[
    X_train.isna().all()
].tolist()

if empty_features:

    raise ValueError(
        f"Completely missing training features: "
        f"{empty_features}"
    )


# ==========================================================
# 12. CALCULATE CLASS WEIGHTS
# ==========================================================

positive_count = int(y_train.eq(1).sum())

negative_count = int(y_train.eq(0).sum())

if positive_count > 0 and negative_count > 0:

    scale_pos_weight = (
        negative_count / positive_count
    )

else:

    scale_pos_weight = None

print("\nTraining positive count:", positive_count)

print("Training negative count:", negative_count)

print("XGBoost scale_pos_weight:", scale_pos_weight)


# ==========================================================
# 13. SAVE RAW FEATURE MATRICES
# ==========================================================

# Keep missing values in these matrices.
# Imputation and scaling must be fitted inside
# the training pipeline, including validation folds.

X_train.to_csv(

    OUTPUT_DIR / "X_train.csv",

    index=False

)

X_test.to_csv(

    OUTPUT_DIR / "X_test.csv",

    index=False

)

y_train.to_csv(

    OUTPUT_DIR / "y_train.csv",

    index=False

)

y_test.to_csv(

    OUTPUT_DIR / "y_test.csv",

    index=False

)


# ==========================================================
# 14. SAVE TRAINING AND TEST METADATA
# ==========================================================

metadata_columns = [

    "date",
    "episode_id",
    "label_status",
    "flood_label",
    "provisional_label",
    "observation_cutoff_date",
    "selected_feature_completeness"

]

train[metadata_columns].to_csv(

    OUTPUT_DIR / "train_metadata.csv",

    index=False

)

test[metadata_columns].to_csv(

    OUTPUT_DIR / "test_metadata.csv",

    index=False

)

train.to_csv(

    OUTPUT_DIR / "train_dataset.csv",

    index=False

)

test.to_csv(

    OUTPUT_DIR / "test_dataset.csv",

    index=False

)


# ==========================================================
# 15. SAVE FEATURE CONFIGURATION
# ==========================================================

configuration = {

    "target": TARGET,

    "label_mode":
        "experimental_assumed_non_events",

    "features": selected_features,

    "number_of_features":
        len(selected_features),

    "train_end_date":
        str(TRAIN_END_DATE.date()),

    "test_start_date":
        str(TEST_START_DATE.date()),

    "minimum_completeness":
        MIN_COMPLETENESS,

    "random_state":
        RANDOM_STATE,

    "scale_pos_weight":
        scale_pos_weight,

    "train_positive_count":
        positive_count,

    "train_negative_count":
        negative_count,

    "test_positive_count":
        int(y_test.eq(1).sum()),

    "test_negative_count":
        int(y_test.eq(0).sum()),

    "preprocessing":
        "fit_inside_training_pipeline"

}

with open(

    OUTPUT_DIR / "ml_configuration.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ==========================================================
# 16. TRAINING-ONLY CORRELATION ANALYSIS
# ==========================================================

correlation = X_train.corr(
    method="spearman"
)

correlation.to_csv(

    OUTPUT_DIR / "feature_correlation.csv"

)


# ==========================================================
# 17. GENERATE DATASET SUMMARY
# ==========================================================

summary = pd.DataFrame({

    "dataset": [
        "train",
        "test"
    ],

    "samples": [
        len(train),
        len(test)
    ],

    "positive_samples": [
        int(y_train.eq(1).sum()),
        int(y_test.eq(1).sum())
    ],

    "negative_samples": [
        int(y_train.eq(0).sum()),
        int(y_test.eq(0).sum())
    ],

    "start_date": [
        train["date"].min(),
        test["date"].min()
    ],

    "end_date": [
        train["date"].max(),
        test["date"].max()
    ]

})

summary.to_csv(

    OUTPUT_DIR / "dataset_summary.csv",

    index=False

)


# ==========================================================
# 18. DISPLAY FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 65)

print("ML DATASET PREPARATION SUMMARY")

print("=" * 65)

print("\nSelected predictors:")

for i, feature in enumerate(
    selected_features,
    start=1
):

    print(f"{i}. {feature}")

print("\nX_train:", X_train.shape)

print("X_test:", X_test.shape)

print("y_train:", y_train.shape)

print("y_test:", y_test.shape)

print("\nDataset summary:")

print(summary.to_string(index=False))

print("\nTraining flood events:")

print(

    train.loc[
        train[TARGET].eq(1),
        ["date", "episode_id"]
    ].to_string(index=False)

)

print("\nTesting flood events:")

print(

    test.loc[
        test[TARGET].eq(1),
        ["date", "episode_id"]
    ].to_string(index=False)

)

print("\nTraining missing values:")

print(X_train.isna().sum())

print("\nOutput directory:", OUTPUT_DIR)

if y_train.nunique() < 2:

    raise ValueError(
        "Training dataset does not contain both classes."
    )

if y_test.nunique() < 2:

    raise ValueError(
        "Testing dataset does not contain both classes."
    )

print("\nWARNING:")

print(
    "The dataset contains assumed non-event labels "
    "and very few independent positive events."
)

print(
    "Model results must be interpreted as "
    "experimental proof-of-concept results."
)

print("\nML dataset preparation completed.")
