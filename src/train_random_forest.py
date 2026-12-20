
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from ml_training_utils import (
    load_ml_data,
    train_and_evaluate
)


# ==========================================================
# 1. LOAD DATA
# ==========================================================

data = load_ml_data()


# ==========================================================
# 2. BUILD RANDOM FOREST PIPELINE
# ==========================================================

model = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "classifier",

        RandomForestClassifier(

            n_estimators=300,

            max_depth=3,

            min_samples_split=10,

            min_samples_leaf=5,

            max_features="sqrt",

            class_weight="balanced",

            bootstrap=True,

            random_state=42,

            n_jobs=-1

        )
    )

])


# ==========================================================
# 3. TRAIN AND EVALUATE
# ==========================================================

metrics = train_and_evaluate(

    model=model,

    model_name="Random Forest",

    model_slug="random_forest",

    data=data,

    threshold=0.5

)

print("\nRandom Forest training completed.")
