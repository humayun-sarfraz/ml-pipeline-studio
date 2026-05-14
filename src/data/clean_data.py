"""Data cleaning module."""
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Clean the dataset."""
    df = df.copy()
    initial_rows = len(df)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")

    target_col = config["dataset"]["target_column"]

    # Remove duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        logger.info(f"Removed {duplicates} duplicate rows")

    # Drop rows with missing target
    missing_target = df[target_col].isnull().sum()
    if missing_target > 0:
        df = df.dropna(subset=[target_col])
        logger.info(f"Dropped {missing_target} rows with missing target")

    # Handle empty strings - replace with NaN
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # Try converting obvious numeric strings
    for col in df.select_dtypes(include=["object"]).columns:
        try:
            converted = pd.to_numeric(df[col], errors="coerce")
            non_null_original = df[col].notna().sum()
            non_null_converted = converted.notna().sum()
            if non_null_converted / max(non_null_original, 1) > 0.9:
                df[col] = converted
                logger.info(f"Converted column '{col}' to numeric")
        except (ValueError, TypeError) as e:
            logger.debug(f"Column '{col}' not convertible to numeric: {e}")

    logger.info(f"Cleaning complete: {initial_rows} -> {len(df)} rows")
    return df
