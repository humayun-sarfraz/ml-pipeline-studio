"""Script to evaluate the saved model."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data.load_data import load_data
from src.data.clean_data import clean_data
from src.data.split_data import split_data
from src.features.feature_engineering import engineer_features
from src.models.load_model import load_model
from src.utils.metrics_utils import compute_classification_metrics, compute_regression_metrics


def main():
    config = load_config()
    df = load_data(config)
    df = clean_data(df, config)
    df = engineer_features(df, config)
    _, X_test, _, y_test = split_data(df, config)

    pipeline, metadata = load_model()
    y_pred = pipeline.predict(X_test)

    problem_type = config["problem"]["type"]
    if problem_type == "classification":
        y_prob = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
        metrics = compute_classification_metrics(y_test, y_pred, y_prob)
    else:
        metrics = compute_regression_metrics(y_test, y_pred)

    print(f"\nModel: {metadata['model_name']}")
    for k, v in metrics.items():
        if k not in ("confusion_matrix", "classification_report"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
