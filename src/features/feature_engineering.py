"""Feature engineering module."""
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def add_churn_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add churn-specific engineered features."""
    df = df.copy()

    if "total_charges" in df.columns and "tenure_months" in df.columns:
        df["charges_per_tenure"] = df["total_charges"] / df["tenure_months"].replace(0, 1)
        logger.info("Added feature: charges_per_tenure")

    if "support_tickets" in df.columns:
        df["has_support_issues"] = (df["support_tickets"] > 0).astype(int)
        logger.info("Added feature: has_support_issues")

    if "tenure_months" in df.columns:
        df["is_long_term_customer"] = (df["tenure_months"] >= 12).astype(int)
        logger.info("Added feature: is_long_term_customer")

    return df


def engineer_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply feature engineering based on the dataset."""
    target_col = config["dataset"]["target_column"]

    if target_col == "churn":
        df = add_churn_features(df)

    logger.info(f"Feature engineering complete: {df.shape[1]} columns")
    return df
