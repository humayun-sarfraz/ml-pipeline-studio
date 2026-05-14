"""Preprocessing module using sklearn pipelines."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_preprocessor(X: pd.DataFrame, config: dict) -> ColumnTransformer:
    """Build a ColumnTransformer preprocessor."""
    preprocessing_config = config.get("preprocessing", {})
    handle_missing = preprocessing_config.get("handle_missing", True)
    scale_numeric = preprocessing_config.get("scale_numeric", True)
    encode_categorical = preprocessing_config.get("encode_categorical", True)

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    logger.info(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    logger.info(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

    # Numeric pipeline
    numeric_steps = []
    if handle_missing:
        numeric_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps) if numeric_steps else "passthrough"

    # Categorical pipeline
    categorical_steps = []
    if handle_missing:
        categorical_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value="missing")))
    if encode_categorical:
        categorical_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
    categorical_pipeline = Pipeline(categorical_steps) if categorical_steps else "passthrough"

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    logger.info("Preprocessor built successfully")
    return preprocessor
