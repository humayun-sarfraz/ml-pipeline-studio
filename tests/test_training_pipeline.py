"""Tests for training pipeline."""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.training_pipeline import run_training_pipeline


@pytest.fixture
def config_paths():
    return {
        "config": "configs/config.yaml",
        "model_config": "configs/model_config.yaml",
    }


def test_training_pipeline_runs(config_paths):
    result = run_training_pipeline(config_paths["config"], config_paths["model_config"])
    assert "best_model" in result
    assert "model_path" in result
    assert os.path.exists(result["model_path"])


def test_model_artifacts_created(config_paths):
    run_training_pipeline(config_paths["config"], config_paths["model_config"])
    assert os.path.exists("artifacts/models/best_model.joblib")
    assert os.path.exists("artifacts/models/model_metadata.json")
    assert os.path.exists("artifacts/metrics/model_comparison.json")
