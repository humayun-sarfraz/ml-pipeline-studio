"""FastAPI application for ML Pipeline Studio."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    TrainingResponse,
)
from api.services import get_prediction_pipeline, load_prediction_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    model_dir = os.getenv("MODEL_DIR", "artifacts/models")
    loaded = load_prediction_pipeline(model_dir)
    if loaded:
        logger.info("Model loaded successfully on startup")
    else:
        logger.warning("No model found — train a model first")
    yield


app = FastAPI(
    title="ML Pipeline Studio",
    description="End-to-End Training, Evaluation & Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    pipeline = get_prediction_pipeline()
    return HealthResponse(status="ok", model_loaded=pipeline is not None)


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
    try:
        results = pipeline.predict(request.records)
        return BatchPredictionResponse(predictions=results)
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
