"""Tests for data validation."""
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.validate_data import validate_dataset


@pytest.fixture
def sample_config():
    return {
        "dataset": {"target_column": "churn", "id_columns": ["customer_id"]},
        "problem": {"type": "classification"},
    }


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "customer_id": [1, 2, 3],
        "tenure_months": [12, 24, 6],
        "monthly_charges": [50.0, 80.0, 30.0],
        "churn": [0, 1, 0],
    })


def test_valid_dataset(sample_df, sample_config):
    report = validate_dataset(sample_df, sample_config)
    assert report["row_count"] == 3
    assert report["target_column"] == "churn"


def test_missing_target_raises(sample_df, sample_config):
    sample_config["dataset"]["target_column"] = "nonexistent"
    with pytest.raises(ValueError, match="Target column"):
        validate_dataset(sample_df, sample_config)


def test_empty_dataset_raises(sample_config):
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(empty_df, sample_config)
