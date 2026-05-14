"""Model training module."""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}

REGRESSORS = {
    "linear_regression": LinearRegression,
    "random_forest_regressor": RandomForestRegressor,
    "gradient_boosting_regressor": GradientBoostingRegressor,
}


def get_model_registry(problem_type: str) -> dict:
    """Get the appropriate model registry."""
    if problem_type == "classification":
        return CLASSIFIERS
    elif problem_type == "regression":
        return REGRESSORS
    raise ValueError(f"Unsupported problem type: {problem_type}")


def train_models(X_train: pd.DataFrame, y_train: pd.Series,
                 config: dict, model_config: dict) -> dict[str, Pipeline]:
    """Train all enabled models and return trained pipelines."""
    problem_type = config["problem"]["type"]
    registry = get_model_registry(problem_type)
    models_conf = model_config.get("models", {})

    trained_models = {}
    preprocessor = build_preprocessor(X_train, config)

    for model_name, model_class in registry.items():
        model_settings = models_conf.get(model_name, {})
        if not model_settings.get("enabled", False):
            logger.info(f"Skipping disabled model: {model_name}")
            continue

        params = model_settings.get("params", {})
        logger.info(f"Training {model_name} with params: {params}")

        estimator = model_class(**params)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        trained_models[model_name] = pipeline
        logger.info(f"Trained {model_name} successfully")

    if not trained_models:
        raise RuntimeError("No models were trained. Check model_config.yaml for enabled models.")

    return trained_models
