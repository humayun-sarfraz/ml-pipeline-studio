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

    # Data quality warnings
    warnings = []
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        warnings.append(f"{duplicate_count} duplicate rows found")
    missing_pct = missing.sum() / (len(df) * len(df.columns)) * 100
    if missing_pct > 5:
        warnings.append(f"High missing value rate: {missing_pct:.1f}%")
    for col in numeric_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            outliers = ((df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr)).sum()
            if outliers > 0:
                warnings.append(f"Column '{col}' has {outliers} potential outliers")

    report = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "missing_values": missing_dict,
        "total_missing": int(missing.sum()),
        "duplicate_rows": duplicate_count,
        "target_column": target_col,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "warnings": warnings,
    }

    problem_type = config.get("problem", {}).get("type", "classification")
    if problem_type == "classification":
        target_dist = df[target_col].value_counts().to_dict()
        report["target_distribution"] = target_dist
        # Check for class imbalance
        if len(target_dist) >= 2:
            counts = list(target_dist.values())
            ratio = min(counts) / max(counts)
            if ratio < 0.2:
                warnings.append(f"Severe class imbalance detected (minority ratio: {ratio:.2f})")
    else:
        report["target_stats"] = {
            "mean": float(df[target_col].mean()),
            "std": float(df[target_col].std()),
            "min": float(df[target_col].min()),
            "max": float(df[target_col].max()),
        }

    logger.info(f"Validation: {report['row_count']} rows, {report['column_count']} columns, {report['total_missing']} missing values")
    if warnings:
        for w in warnings:
            logger.warning(f"Data quality: {w}")
    return report
