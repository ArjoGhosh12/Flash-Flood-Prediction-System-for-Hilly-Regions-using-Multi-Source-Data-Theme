
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier

from ml_training_utils import (
    load_ml_data,
    train_and_evaluate
)


# ==========================================================
# 1. LOAD DATA
# ==========================================================

data = load_ml_data()

y_train = data[2]


# ==========================================================
# 2. CALCULATE CLASS IMBALANCE WEIGHT
# ==========================================================

positive_count = int(
    y_train.eq(1).sum()
)

negative_count = int(
    y_train.eq(0).sum()
)

if positive_count == 0:

    raise ValueError(
        "No positive training observations."
    )

scale_pos_weight = (
    negative_count / positive_count
)

print(
    "XGBoost scale_pos_weight:",
    scale_pos_weight
)


# ==========================================================
# 3. BUILD XGBOOST PIPELINE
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

        XGBClassifier(

            objective="binary:logistic",

            eval_metric="logloss",

            n_estimators=150,

            max_depth=2,

            learning_rate=0.03,

            subsample=1.0,

            colsample_bytree=0.8,

            min_child_weight=5,

            gamma=0.5,

            reg_alpha=0.5,

            reg_lambda=5.0,

            scale_pos_weight=scale_pos_weight,

            tree_method="hist",

            device="cpu",

            random_state=42,

            n_jobs=-1,

            verbosity=0

        )
    )

])


# ==========================================================
# 4. TRAIN AND EVALUATE
# ==========================================================

metrics = train_and_evaluate(

    model=model,

    model_name="XGBoost",

    model_slug="xgboost",

    data=data,

    threshold=0.5

)

print("\nXGBoost training completed.")
