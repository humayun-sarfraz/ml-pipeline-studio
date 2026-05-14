"""Model loading module."""
import joblib
from sklearn.pipeline import Pipeline

from src.utils.file_utils import load_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_model(model_dir: str = "artifacts/models") -> tuple[Pipeline, dict]:
    """Load saved model pipeline and metadata."""
    model_path = f"{model_dir}/best_model.joblib"
    metadata_path = f"{model_dir}/model_metadata.json"

    pipeline = joblib.load(model_path)
    logger.info(f"Model loaded: {model_path}")

    metadata = load_json(metadata_path)
    logger.info(f"Metadata loaded: {metadata_path}")

    return pipeline, metadata
