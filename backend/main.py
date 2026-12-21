
from contextlib import asynccontextmanager
from backend.live_router import router as live_router
from datetime import date

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request
)

from fastapi.middleware.cors import CORSMiddleware

from backend.config import (
    API_VERSION,
    DISTRICT
)

from backend.schemas import (
    ModelType,
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

from backend.services import (
    FloodPredictionService
)


# ==========================================================
# 1. APPLICATION LIFESPAN
# ==========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting Flood Prediction Backend...")

    app.state.service = FloodPredictionService()

    yield

    print("Shutting down backend...")


# ==========================================================
# 2. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(

    title="Flash Flood Prediction System",

    description=(
        "Experimental historical flash flood "
        "assessment for Chamoli, Uttarakhand."
    ),

    version=API_VERSION,

    lifespan=lifespan

)

app.include_router(live_router)
# ==========================================================
# 3. CORS CONFIGURATION
# ==========================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:3000",

        "http://127.0.0.1:3000",

        "http://localhost:5173",

        "http://127.0.0.1:5173",

        "http://localhost:8501",

        "http://127.0.0.1:8501",

        "https://flash-flood-prediction-system-for-h.vercel.app",

    ],

    allow_credentials=True,

    allow_methods=["GET", "POST"],

    allow_headers=["*"]

)


# ==========================================================
# 4. SERVICE HELPER
# ==========================================================

def get_service(request: Request):

    return request.app.state.service


def execute_service(function, *args):

    try:

        return function(*args)

    except KeyError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


# ==========================================================
# 5. ROOT ENDPOINT
# ==========================================================

@app.get("/")
def root():

    return {

        "application":
            "Flash Flood Prediction System",

        "district": DISTRICT,

        "version": API_VERSION,

        "status": "Running",

        "documentation": "/docs",

        "assessment_type":
            "Experimental historical assessment"

    }


# ==========================================================
# 6. HEALTH CHECK
# ==========================================================

@app.get(
    "/api/health",
    response_model=HealthResponse
)
def health(request: Request):

    service = get_service(request)

    return {

        "status": "healthy",

        "version": API_VERSION,

        "district": DISTRICT,

        "available_models":
            list(service.models.keys()),

        "historical_observations":
            len(service.features),

        "spatial_units":
            len(service.spatial_data)

    }


# ==========================================================
# 7. AVAILABLE MODELS
# ==========================================================

@app.get("/api/models")
def models(request: Request):

    return get_service(
        request
    ).get_models()


# ==========================================================
# 8. AVAILABLE HISTORICAL DATES
# ==========================================================

@app.get("/api/dates")
def dates(request: Request):

    return get_service(
        request
    ).get_dates()


# ==========================================================
# 9. ML PREDICTION
# ==========================================================

@app.post(
    "/api/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    service = get_service(request)

    return execute_service(

        service.predict,

        payload.date,

        payload.model.value

    )


# ==========================================================
# 10. ENVIRONMENTAL CONDITIONS
# ==========================================================

@app.get("/api/environment")
def environment(
    date: date,
    request: Request
):

    return execute_service(

        get_service(request).get_environment,

        date

    )


# ==========================================================
# 11. VILLAGE HAZARD ASSESSMENTS
# ==========================================================

@app.get("/api/villages")
def villages(

    date: date,

    request: Request,

    model: ModelType = (
        ModelType.LOGISTIC_REGRESSION
    ),

    limit: int = Query(
        default=100,
        ge=1,
        le=2000
    )

):

    return execute_service(

        get_service(request).get_village_hazards,

        date,

        model.value,

        limit

    )


# ==========================================================
# 12. SPATIAL HAZARD SUMMARY
# ==========================================================

@app.get("/api/spatial-summary")
def spatial_summary(

    date: date,

    request: Request,

    model: ModelType = (
        ModelType.LOGISTIC_REGRESSION
    )

):

    return execute_service(

        get_service(request).get_spatial_summary,

        date,

        model.value

    )


# ==========================================================
# 13. GEOGRAPHICAL MAP DATA
# ==========================================================

@app.get("/api/map")
def hazard_map(

    date: date,

    request: Request,

    model: ModelType = (
        ModelType.LOGISTIC_REGRESSION
    )

):

    return execute_service(

        get_service(request).get_geojson,

        date,

        model.value

    )


# ==========================================================
# 14. HISTORICAL FLOOD EVENTS
# ==========================================================

@app.get("/api/flood-events")
def flood_events(request: Request):

    return get_service(
        request
    ).get_flood_events()


# ==========================================================
# 15. MODEL PERFORMANCE
# ==========================================================

@app.get("/api/model-performance")
def model_performance(request: Request):

    return execute_service(

        get_service(request).get_model_performance

    )
