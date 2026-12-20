
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class ModelType(str, Enum):

    LOGISTIC_REGRESSION = "logistic_regression"

    RANDOM_FOREST = "random_forest"

    XGBOOST = "xgboost"


class PredictionRequest(BaseModel):

    date: date

    model: ModelType = (
        ModelType.LOGISTIC_REGRESSION
    )


class PredictionResponse(BaseModel):

    date: str

    district: str

    model: str

    hazard_score: float = Field(
        ge=0,
        le=1
    )

    hazard_level: str

    predicted_label: int

    decision_threshold: float

    feature_completeness: float

    observation_cutoff_date: str

    prediction_period: str

    assessment_type: str = (
        "experimental_historical_assessment"
    )


class HealthResponse(BaseModel):

    status: str

    version: str

    district: str

    available_models: list[str]

    historical_observations: int

    spatial_units: int
