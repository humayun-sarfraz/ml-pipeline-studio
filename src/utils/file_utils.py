"""File utility functions."""
import json
from pathlib import Path
from typing import Any


def save_json(data: Any, path: str) -> None:
    """Save data as a JSON file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str) -> Any:
    """Load data from a JSON file."""
    with open(path, "r") as f:
        return json.load(f)
