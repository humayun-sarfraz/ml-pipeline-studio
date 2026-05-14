"""Dataset validation module."""
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_dataset(df: pd.DataFrame, config: dict) -> dict:
    """Validate the dataset and return a validation report."""
    target_col = config["dataset"]["target_column"]

    if df.empty:
        raise ValueError("Dataset is empty")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset. Available: {list(df.columns)}")

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    missing = df.isnull().sum()
    missing_dict = {col: int(count) for col, count in missing.items() if count > 0}

    report = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "missing_values": missing_dict,
        "total_missing": int(missing.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": target_col,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
    }

    problem_type = config.get("problem", {}).get("type", "classification")
    if problem_type == "classification":
        report["target_distribution"] = df[target_col].value_counts().to_dict()
    else:
        report["target_stats"] = {
            "mean": float(df[target_col].mean()),
            "std": float(df[target_col].std()),
            "min": float(df[target_col].min()),
            "max": float(df[target_col].max()),
        }

    logger.info(f"Validation report: {report['row_count']} rows, {report['column_count']} columns, {report['total_missing']} missing values")
    return report
