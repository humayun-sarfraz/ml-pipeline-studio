"""API request/response schemas."""
from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Single prediction request with flexible fields."""
    model_config = {"extra": "allow"}


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Single prediction response."""
    prediction: int | float
    prediction_label: str | None = None
    probability: float | None = None
    model_version: str | None = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[dict[str, Any]]
    count: int = 0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    api_version: str | None = None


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


class ValidationReportResponse(BaseModel):
    """Validation report response."""
    row_count: int
    column_count: int
    missing_values: dict[str, int] = {}
    total_missing: int = 0
    duplicate_rows: int = 0
    target_column: str
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    warnings: list[str] = []
    target_distribution: dict[str, int] | None = None
    target_stats: dict[str, float] | None = None
