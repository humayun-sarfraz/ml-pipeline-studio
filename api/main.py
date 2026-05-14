"""FastAPI application for ML Pipeline Studio."""
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    TrainingResponse,
    ValidationReportResponse,
)
from api.services import get_prediction_pipeline, load_prediction_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

API_VERSION = "1.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    model_dir = os.getenv("MODEL_DIR", "artifacts/models")
    loaded = load_prediction_pipeline(model_dir)
    if loaded:
        logger.info("Model loaded successfully on startup")
    else:
        logger.warning("No model found - train a model first")
    yield


app = FastAPI(
    title="ML Pipeline Studio",
    description="End-to-End Training, Evaluation & Prediction API",
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_timing(request: Request, call_next):
    """Add X-Process-Time header to all responses."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.perf_counter() - start:.4f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch unhandled exceptions and return structured error."""
    logger.error(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    pipeline = get_prediction_pipeline()
    return HealthResponse(
        status="ok",
        model_loaded=pipeline is not None,
        api_version=API_VERSION,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    """Get model information."""
    pipeline = get_prediction_pipeline()
    if pipeline is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    meta = pipeline.metadata
    return ModelInfoResponse(
        model_name=meta.get("model_name", "unknown"),
        problem_type=meta.get("problem_type", "unknown"),
        target_column=meta.get("target_column", "unknown"),
        trained_at=meta.get("trained_at"),
        metrics=meta.get("metrics", {}),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a single prediction."""
    pipeline = get_prediction_pipeline()
    if pipeline is None:
        raise HTTPException(status_code=503, detail="No model loaded. Train a model first.")
    try:
        data = request.model_dump()
        results = pipeline.predict(data)
        return PredictionResponse(**results[0])
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """Make batch predictions."""
    pipeline = get_prediction_pipeline()
    if pipeline is None:
        raise HTTPException(status_code=503, detail="No model loaded. Train a model first.")
    if len(request.records) > 1000:
        raise HTTPException(status_code=400, detail="Batch size exceeds maximum of 1000 records")
    try:
        results = pipeline.predict(request.records)
        return BatchPredictionResponse(predictions=results, count=len(results))
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/train", response_model=TrainingResponse)
def train_model():
    """Trigger model training."""
    try:
        config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
        model_config_path = os.getenv("MODEL_CONFIG_PATH", "configs/model_config.yaml")

        from src.pipeline.training_pipeline import run_training_pipeline
        result = run_training_pipeline(config_path, model_config_path)

        load_prediction_pipeline()

        return TrainingResponse(
            status="success",
            best_model=result["best_model"],
            message=f"Training complete. Best model: {result['best_model']}",
        )
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/validation", response_model=ValidationReportResponse)
def validation_report():
    """Get the latest dataset validation report."""
    from src.utils.file_utils import load_json
    reports_dir = os.getenv("REPORTS_DIR", "artifacts/reports")
    report_path = f"{reports_dir}/validation_report.json"
    try:
        report = load_json(report_path)
        return ValidationReportResponse(**report)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No validation report found. Train a model first.")
