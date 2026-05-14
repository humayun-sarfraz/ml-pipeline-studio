"""Dataset loading module."""
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Columns: {list(df.columns)}")
    return df


def load_data(config: dict) -> pd.DataFrame:
    """Load dataset based on configuration."""
    path = config["dataset"]["path"]
    return load_csv(path)
