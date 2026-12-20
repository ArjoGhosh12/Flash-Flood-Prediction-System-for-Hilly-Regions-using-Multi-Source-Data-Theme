
import json
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import unicodedata

from backend.config import (
    AVAILABLE_MODELS,
    FEATURE_PATH,
    SUSCEPTIBILITY_PATH,
    BOUNDARY_PATH,
    MODEL_COMPARISON_PATH,
    DISTRICT,
    HAZARD_COLORS
)


# ==========================================================
# 1. HELPER FUNCTIONS
# ==========================================================

def classify_hazard(score):

    if pd.isna(score):
        return "Unknown"

    if score < 0.20:
        return "Very Low"

    if score < 0.40:
        return "Low"

    if score < 0.60:
        return "Moderate"

    if score < 0.80:
        return "High"

    return "Very High"


def normalize_name(value):

    if pd.isna(value):
        return pd.NA

    value = unicodedata.normalize(
        "NFKC",
        str(value)
    )

    value = " ".join(
        value.strip().casefold().split()
    )

    return value if value else pd.NA


def normalize_code(series):

    codes = pd.to_numeric(
        series,
        errors="coerce"
    )

    codes = codes.where(
        codes.gt(0)
        & codes.mod(1).eq(0)
    )

    return codes.astype(
        "Int64"
    ).astype("string")


def dataframe_to_records(df):

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )


# ==========================================================
# 2. FLOOD PREDICTION SERVICE
# ==========================================================

class FloodPredictionService:

    def __init__(self):

        self.models = {}

        self.features = None

        self.susceptibility = None

        self.boundaries = None

        self.spatial_data = None

        self.load_resources()


    # ======================================================
    # 3. LOAD RESOURCES
    # ======================================================

    def load_resources(self):

        print("Loading trained ML models...")

        for name, path in AVAILABLE_MODELS.items():

            if path.exists():

                self.models[name] = joblib.load(
                    path
                )

                print("Loaded:", name)

        if not self.models:

            raise RuntimeError(
                "No trained ML models found."
            )

        print("Loading historical features...")

        self.features = pd.read_csv(
            FEATURE_PATH
        )

        self.features["date"] = pd.to_datetime(
            self.features["date"],
            errors="raise"
        ).dt.normalize()

        if self.features["date"].duplicated().any():

            raise ValueError(
                "Duplicate historical dates."
            )

        self.features = self.features.sort_values(
            "date"
        ).reset_index(drop=True)

        print("Loading static susceptibility...")

        self.susceptibility = pd.read_csv(
            SUSCEPTIBILITY_PATH
        )

        print("Loading geographical boundaries...")

        self.boundaries = gpd.read_file(
            BOUNDARY_PATH
        )

        if self.boundaries.crs is None:

            raise ValueError(
                "Boundary CRS is missing."
            )

        self.boundaries = self.boundaries.to_crs(
            "EPSG:4326"
        )

        self.prepare_spatial_data()

        print("Backend resources loaded.")


    # ======================================================
    # 4. PREPARE SPATIAL DATA
    # ======================================================

    def prepare_spatial_data(self):

        boundaries = self.boundaries.copy()

        static = self.susceptibility.copy()

        boundaries["_name_key"] = (
            boundaries["Vill_name"]
            .apply(normalize_name)
        )

        boundaries["_lgd_key"] = normalize_code(
            boundaries["Vill_LGD"]
        )

        static["_name_key"] = (
            static["village_name"]
            .apply(normalize_name)
        )

        static["_lgd_key"] = normalize_code(
            static["village_lgd_code"]
        )

        keys = [
            "_name_key",
            "_lgd_key"
        ]

        boundary_ambiguous = (

            boundaries.duplicated(
                keys,
                keep=False
            )

            | boundaries[keys].isna().any(axis=1)

        )

        static_ambiguous = (

            static.duplicated(
                keys,
                keep=False
            )

            | static[keys].isna().any(axis=1)

        )

        boundaries["_ambiguous"] = (
            boundary_ambiguous
        )

        safe_static = static.loc[
            ~static_ambiguous,
            keys + [
                "spatial_unit_id",
                "static_susceptibility_index"
            ]
        ].copy()

        merged = boundaries.merge(

            safe_static,

            on=keys,

            how="left",

            validate="many_to_one",

            indicator=True

        )

        unmatched = (

            merged["_merge"].ne("both")

            | merged["_ambiguous"]

        )

        merged.loc[
            unmatched,
            "static_susceptibility_index"
        ] = np.nan

        merged.loc[
            unmatched,
            "spatial_unit_id"
        ] = pd.NA

        merged["mapping_status"] = np.where(

            unmatched,

            "Unmatched or Ambiguous",

            "Matched"

        )

        merged["village_name"] = (
            merged["Vill_name"]
        )

        merged["village_lgd_code"] = (
            merged["Vill_LGD"]
        )

        merged["static_susceptibility_index"] = (
            pd.to_numeric(
                merged["static_susceptibility_index"],
                errors="coerce"
            )
        )

        merged["static_susceptibility_index"] = (
            merged["static_susceptibility_index"]
            .where(
                merged["static_susceptibility_index"]
                .between(0, 1)
            )
        )

        self.spatial_data = gpd.GeoDataFrame(

            merged,

            geometry="geometry",

            crs="EPSG:4326"

        )

        if unmatched.all():

            raise RuntimeError(
                "No reliable spatial matches."
            )

        print(
            "Matched spatial records:",
            int((~unmatched).sum())
        )

        print(
            "Unmatched spatial records:",
            int(unmatched.sum())
        )


    # ======================================================
    # 5. GET AVAILABLE MODELS
    # ======================================================

    def get_models(self):

        return [

            {

                "id": name,

                "name": artifact["model_name"],

                "features": artifact["features"],

                "threshold": artifact["threshold"]

            }

            for name, artifact in self.models.items()

        ]


    # ======================================================
    # 6. GET AVAILABLE DATES
    # ======================================================

    def get_dates(self):

        dates = self.features["date"]

        return {

            "start_date":
                dates.min().strftime("%Y-%m-%d"),

            "end_date":
                dates.max().strftime("%Y-%m-%d"),

            "total_days": len(dates),

            "dates":
                dates.dt.strftime(
                    "%Y-%m-%d"
                ).tolist()

        }


    # ======================================================
    # 7. GET HISTORICAL FEATURE ROW
    # ======================================================

    def get_feature_row(self, selected_date):

        selected_date = pd.Timestamp(
            selected_date
        ).normalize()

        row = self.features.loc[
            self.features["date"].eq(selected_date)
        ].copy()

        if row.empty:

            raise KeyError(
                f"No historical data for "
                f"{selected_date.date()}"
            )

        return row


    # ======================================================
    # 8. DISTRICT-LEVEL ML PREDICTION
    # ======================================================

    def predict(self, selected_date, model_name):

        if model_name not in self.models:

            raise KeyError(
                f"Model unavailable: {model_name}"
            )

        artifact = self.models[model_name]

        model = artifact["model"]

        feature_names = artifact["features"]

        threshold = float(
            artifact["threshold"]
        )

        config = artifact[
            "training_configuration"
        ]

        row = self.get_feature_row(
            selected_date
        )

        X = row[feature_names].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        completeness = float(
            X.notna().mean(axis=1).iloc[0]
        )

        minimum = config.get(
            "minimum_completeness",
            0.60
        )

        if completeness < minimum:

            raise ValueError(
                "Insufficient environmental data."
            )

        if X[
            "forecast_rainfall_daily_mm"
        ].isna().any():

            raise ValueError(
                "Daily rainfall data is unavailable."
            )

        score = float(

            model.predict_proba(X)[0, 1]

        )

        if not np.isfinite(score):

            raise ValueError(
                "Invalid model prediction."
            )

        target_date = row["date"].iloc[0]

        train_end = pd.Timestamp(
            config["train_end_date"]
        )

        test_start = pd.Timestamp(
            config["test_start_date"]
        )

        if target_date <= train_end:

            period = "Training Period"

        elif target_date >= test_start:

            period = "Test Period"

        else:

            period = "Temporal Gap"

        return {

            "date":
                target_date.strftime("%Y-%m-%d"),

            "district": DISTRICT,

            "model": artifact["model_name"],

            "hazard_score": score,

            "hazard_level":
                classify_hazard(score),

            "predicted_label":
                int(score >= threshold),

            "decision_threshold": threshold,

            "feature_completeness":
                completeness,

            "observation_cutoff_date":
                str(
                    row[
                        "observation_cutoff_date"
                    ].iloc[0]
                ),

            "prediction_period": period,

            "assessment_type":
                "experimental_historical_assessment"

        }


    # ======================================================
    # 9. VILLAGE-LEVEL COMPOSITE HAZARD
    # ======================================================

    def calculate_spatial_hazard(
        self,
        selected_date,
        model_name
    ):

        prediction = self.predict(
            selected_date,
            model_name
        )

        result = self.spatial_data.copy()

        result["date"] = prediction["date"]

        result["ml_hazard_score"] = (
            prediction["hazard_score"]
        )

        result["composite_hazard_index"] = (

            result["static_susceptibility_index"]

            * result["ml_hazard_score"]

        )

        result["composite_hazard_level"] = (

            result["composite_hazard_index"]

            .apply(classify_hazard)

        )

        result["hazard_color"] = (

            result["composite_hazard_level"]

            .map(HAZARD_COLORS)

        )

        result["hazard_rank"] = (

            result["composite_hazard_index"]

            .rank(
                method="min",
                ascending=False
            )

        )

        result["model_name"] = prediction["model"]

        result["prediction_period"] = (
            prediction["prediction_period"]
        )

        return result


    # ======================================================
    # 10. VILLAGE HAZARD SUMMARY
    # ======================================================

    def get_spatial_summary(
        self,
        selected_date,
        model_name
    ):

        result = self.calculate_spatial_hazard(
            selected_date,
            model_name
        )

        distribution = (

            result["composite_hazard_level"]

            .value_counts()

            .to_dict()

        )

        return {

            "date": str(selected_date),

            "model": model_name,

            "total_spatial_units": len(result),

            "valid_assessments": int(

                result[
                    "composite_hazard_index"
                ].notna().sum()

            ),

            "hazard_distribution": distribution

        }


    # ======================================================
    # 11. GET VILLAGE HAZARD RECORDS
    # ======================================================

    def get_village_hazards(
        self,
        selected_date,
        model_name,
        limit=100
    ):

        result = self.calculate_spatial_hazard(
            selected_date,
            model_name
        )

        result = result.sort_values(

            "composite_hazard_index",

            ascending=False,

            na_position="last"

        )

        columns = [

            "spatial_unit_id",

            "village_name",

            "village_lgd_code",

            "static_susceptibility_index",

            "ml_hazard_score",

            "composite_hazard_index",

            "composite_hazard_level",

            "hazard_rank",

            "mapping_status"

        ]

        return dataframe_to_records(
            result[columns].head(limit)
        )


    # ======================================================
    # 12. GENERATE GEOJSON
    # ======================================================

    def get_geojson(
        self,
        selected_date,
        model_name
    ):

        result = self.calculate_spatial_hazard(
            selected_date,
            model_name
        )

        columns = [

            "spatial_unit_id",

            "village_name",

            "date",

            "static_susceptibility_index",

            "ml_hazard_score",

            "composite_hazard_index",

            "composite_hazard_level",

            "hazard_color",

            "mapping_status",

            "model_name",

            "prediction_period",

            "geometry"

        ]

        return json.loads(

            result[columns].to_json(
                na="null"
            )

        )


    # ======================================================
    # 13. HISTORICAL ENVIRONMENTAL CONDITIONS
    # ======================================================

    def get_environment(self, selected_date):

        row = self.get_feature_row(
            selected_date
        )

        columns = [

            "date",

            "observation_cutoff_date",

            "forecast_rainfall_daily_mm",

            "forecast_rainfall_spatial_max_mm",

            "forecast_rainfall_sum_3d",

            "forecast_rainfall_sum_7d",

            "forecast_soil_moisture_daily",

            "forecast_soil_moisture_mean_7d",

            "forecast_antecedent_precipitation_index"

        ]

        return dataframe_to_records(
            row[columns]
        )[0]


    # ======================================================
    # 14. HISTORICAL FLOOD EVENTS
    # ======================================================

    def get_flood_events(self):

        events = self.features.loc[

            self.features[
                "provisional_label"
            ].eq(1),

            [
                "date",
                "episode_id",
                "label_status"
            ]

        ]

        return dataframe_to_records(events)


    # ======================================================
    # 15. MODEL PERFORMANCE
    # ======================================================

    def get_model_performance(self):

        if not MODEL_COMPARISON_PATH.exists():

            raise FileNotFoundError(
                "Model comparison results unavailable."
            )

        comparison = pd.read_csv(
            MODEL_COMPARISON_PATH
        )

        return dataframe_to_records(
            comparison
        )
