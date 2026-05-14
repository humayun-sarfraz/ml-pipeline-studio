"""Model evaluation module."""
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils.file_utils import save_json
from src.utils.logger import get_logger
from src.utils.metrics_utils import compute_classification_metrics, compute_regression_metrics

logger = get_logger(__name__)


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                   model_name: str, config: dict) -> dict:
    """Evaluate a single model."""
    problem_type = config["problem"]["type"]
    y_pred = pipeline.predict(X_test)

    if problem_type == "classification":
        y_prob = None
        if hasattr(pipeline, "predict_proba"):
            try:
                y_prob = pipeline.predict_proba(X_test)
            except Exception as e:
                logger.warning(f"Could not get probabilities for {model_name}: {e}")
        metrics = compute_classification_metrics(y_test, y_pred, y_prob)
    else:
        metrics = compute_regression_metrics(y_test, y_pred)

    metrics["model_name"] = model_name
    logger.info(f"Evaluated {model_name}: {_format_metrics(metrics, problem_type)}")
    return metrics


def _format_metrics(metrics: dict, problem_type: str) -> str:
    if problem_type == "classification":
        return f"accuracy={metrics['accuracy']:.4f}, f1={metrics['f1_score']:.4f}"
    return f"rmse={metrics.get('rmse', 0):.4f}, r2={metrics.get('r2_score', 0):.4f}"


def evaluate_all_models(trained_models: dict, X_test: pd.DataFrame,
                        y_test: pd.Series, config: dict) -> dict:
    """Evaluate all trained models."""
    results = {}
    metrics_dir = config["artifacts"]["metrics_dir"]

    for model_name, pipeline in trained_models.items():
        metrics = evaluate_model(pipeline, X_test, y_test, model_name, config)
        results[model_name] = metrics
        save_json(metrics, f"{metrics_dir}/{model_name}_metrics.json")

    return results
