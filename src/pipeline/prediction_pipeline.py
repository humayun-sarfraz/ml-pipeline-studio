"""Prediction pipeline module."""
import pandas as pd

from src.config import load_config
from src.features.feature_engineering import engineer_features
from src.models.load_model import load_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PredictionPipeline:
    """Handles model loading and predictions."""

    def __init__(self, model_dir: str = "artifacts/models"):
        self.pipeline, self.metadata = load_model(model_dir)
        self.problem_type = self.metadata.get("problem_type", "classification")
        try:
            self.config = load_config()
        except FileNotFoundError:
            self.config = {
                "dataset": {"target_column": self.metadata.get("target_column", "target")},
            }
        logger.info(f"Prediction pipeline ready: {self.metadata.get('model_name')}")

    def predict(self, data: dict | list[dict]) -> list[dict]:
        """Make predictions for one or more records."""
        if isinstance(data, dict):
            data = [data]

        df = pd.DataFrame(data)
        df = engineer_features(df, self.config)
        predictions = self.pipeline.predict(df)

        # Get all probabilities at once for efficiency
        probas = None
        if self.problem_type == "classification" and hasattr(self.pipeline, "predict_proba"):
            try:
                probas = self.pipeline.predict_proba(df)
            except Exception as e:
                logger.warning(f"Could not compute probabilities: {e}")

        results = []
        for i, pred in enumerate(predictions):
            result = {"prediction": int(pred) if self.problem_type == "classification" else float(pred)}

            if self.problem_type == "classification":
                result["prediction_label"] = self._get_label(pred)
                if probas is not None:
                    result["probability"] = round(float(probas[i].max()), 4)

            result["model_version"] = self.metadata.get("trained_at", "unknown")
            results.append(result)

        return results

    def _get_label(self, pred) -> str:
        target = self.metadata.get("target_column", "target")
        if int(pred) == 1:
            return target
        return f"not_{target}"
