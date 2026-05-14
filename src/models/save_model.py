"""Model saving module."""
from datetime import datetime, timezone

import joblib

from src.utils.file_utils import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_model(pipeline, model_name: str, metrics: dict, config: dict) -> str:
    """Save the best model pipeline and metadata."""
    model_dir = config["artifacts"]["model_dir"]
    model_path = f"{model_dir}/best_model.joblib"

    joblib.dump(pipeline, model_path)
    logger.info(f"Model saved: {model_path}")

    metadata = {
        "model_name": model_name,
        "problem_type": config["problem"]["type"],
        "target_column": config["dataset"]["target_column"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {k: v for k, v in metrics.items() if k not in ("confusion_matrix", "classification_report", "model_name")},
        "config": {
            "test_size": config.get("split", {}).get("test_size"),
            "random_state": config.get("split", {}).get("random_state"),
        },
    }

    metadata_path = f"{model_dir}/model_metadata.json"
    save_json(metadata, metadata_path)
    logger.info(f"Metadata saved: {metadata_path}")

    return model_path
