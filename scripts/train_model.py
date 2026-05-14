"""Script to run the training pipeline."""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.training_pipeline import run_training_pipeline


def main():
    parser = argparse.ArgumentParser(description="Train ML models")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--model-config", default="configs/model_config.yaml", help="Path to model config file")
    args = parser.parse_args()

    result = run_training_pipeline(args.config, args.model_config)
    print(f"\nBest model: {result['best_model']}")
    print(f"Model saved to: {result['model_path']}")


if __name__ == "__main__":
    main()
