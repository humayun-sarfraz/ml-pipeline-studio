"""Train/test split module."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger(__name__)


def split_data(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into train and test sets."""
    target_col = config["dataset"]["target_column"]
    id_columns = config["dataset"].get("id_columns", [])

    # Drop ID columns from features
    feature_cols = [c for c in df.columns if c != target_col and c not in id_columns]

    X = df[feature_cols]
    y = df[target_col]

    split_config = config.get("split", {})
    test_size = split_config.get("test_size", 0.2)
    random_state = split_config.get("random_state", 42)
    stratify_flag = split_config.get("stratify", True)
    problem_type = config.get("problem", {}).get("type", "classification")

    stratify = y if (stratify_flag and problem_type == "classification") else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    logger.info(f"Split: train={len(X_train)}, test={len(X_test)}")
    return X_train, X_test, y_train, y_test
