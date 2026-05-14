"""Configuration loader for ML Pipeline Studio."""
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str) -> dict[str, Any]:
    """Load a YAML configuration file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


def load_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    """Load the main project configuration."""
    return load_yaml(config_path)


def load_model_config(model_config_path: str = "configs/model_config.yaml") -> dict[str, Any]:
    """Load model-specific configuration."""
    return load_yaml(model_config_path)


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).parent.parent


def ensure_directories(config: dict[str, Any]) -> None:
    """Create output directories if they don't exist."""
    artifacts = config.get("artifacts", {})
    for key in ["model_dir", "metrics_dir", "reports_dir"]:
        dir_path = artifacts.get(key)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
