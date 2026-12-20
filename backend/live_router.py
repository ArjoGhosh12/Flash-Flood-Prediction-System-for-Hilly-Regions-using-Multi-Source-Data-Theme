from fastapi import APIRouter, HTTPException

from backend import live_services as services
from fastapi import Request
router = APIRouter(
    prefix="/api/live",
    tags=["Live Monitoring"]
)


def execute(function, *args):

    try:
        return function(*args)

    except (FileNotFoundError, KeyError) as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@router.get("/predictions")
def predictions():

    return execute(
        services.get_live_predictions
    )


@router.get("/prediction")
def prediction(model: str = "logistic_regression"):

    return execute(
        services.get_live_prediction,
        model
    )


@router.get("/weather")
def weather():

    return execute(
        services.get_weather_forecast
    )


@router.get("/data-quality")
def data_quality():

    return execute(
        services.get_live_data_quality
    )


@router.get("/environment")
def environment(model: str = "logistic_regression"):

    return execute(
        services.get_live_environment,
        model
    )


@router.get("/alerts")
def alerts():

    return execute(
        services.get_live_alerts
    )


@router.get("/pipeline-status")
def pipeline_status():

    return execute(
        services.get_pipeline_status
    )
@router.get("/map")
def live_map(
    request: Request,
    model: str = "logistic_regression"
):

    return execute(
        services.get_live_map,
        request.app.state.service,
        model
    )


@router.get("/villages")
def live_villages(
    request: Request,
    model: str = "logistic_regression"
):

    return execute(
        services.get_live_villages,
        request.app.state.service,
        model
    )


@router.get("/summary")
def live_summary(
    request: Request,
    model: str = "logistic_regression"
):

    return execute(
        services.get_live_summary,
        request.app.state.service,
        model
    )