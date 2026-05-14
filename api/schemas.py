"""API request/response schemas."""
from typing import Any

from pydantic import BaseModel


class PredictionRequest(BaseModel):
    """Single prediction request with flexible fields."""
    model_config = {"extra": "allow"}


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    records: list[dict[str, Any]]


class PredictionResponse(BaseModel):
    """Single prediction response."""
    prediction: int | float
    prediction_label: str | None = None
    probability: float | None = None
    model_version: str | None = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Model info response."""
    model_name: str
    problem_type: str
    target_column: str
    trained_at: str | None = None
    metrics: dict[str, Any] = {}


class TrainingResponse(BaseModel):
    """Training response."""
    status: str
    best_model: str | None = None
    message: str
