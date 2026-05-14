"""API service layer."""
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

_prediction_pipeline: PredictionPipeline | None = None


def get_prediction_pipeline() -> PredictionPipeline | None:
    """Get the current prediction pipeline."""
    return _prediction_pipeline


def load_prediction_pipeline(model_dir: str = "artifacts/models") -> bool:
    """Load the prediction pipeline."""
    global _prediction_pipeline
    try:
        _prediction_pipeline = PredictionPipeline(model_dir)
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        _prediction_pipeline = None
        return False
