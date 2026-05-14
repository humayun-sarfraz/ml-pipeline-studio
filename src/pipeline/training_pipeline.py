"""Training pipeline orchestrator."""
import os
import time

from src.config import ensure_directories, load_config, load_model_config
from src.data.clean_data import clean_data
from src.data.load_data import load_data
from src.data.split_data import split_data
from src.data.validate_data import validate_dataset
from src.features.feature_engineering import engineer_features
from src.models.compare import compare_models
from src.models.evaluate import evaluate_all_models
from src.models.save_model import save_model
from src.models.train import train_models
from src.utils.file_utils import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _try_mlflow_log(best_name: str, best_metrics: dict, config: dict, model_config: dict):
    """Optionally log to MLflow if enabled."""
    if not os.getenv("MLFLOW_ENABLED", "false").lower() == "true":
        return
    try:
        import mlflow
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "ml-pipeline-studio")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=best_name):
            model_params = model_config.get("models", {}).get(best_name, {}).get("params", {})
            mlflow.log_params(model_params)
            for k, v in best_metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)
            mlflow.log_param("problem_type", config["problem"]["type"])
            mlflow.log_param("target_column", config["dataset"]["target_column"])
        logger.info(f"MLflow: logged run for {best_name}")
    except ImportError:
        logger.warning("MLflow not installed - skipping experiment tracking")
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")


def run_training_pipeline(config_path: str = "configs/config.yaml",
                          model_config_path: str = "configs/model_config.yaml") -> dict:
    """Run the full training pipeline."""
    pipeline_start = time.perf_counter()

    logger.info("=" * 60)
    logger.info("ML Pipeline Studio - Training Pipeline")
    logger.info("=" * 60)

    # Load configs
    config = load_config(config_path)
    model_config = load_model_config(model_config_path)
    ensure_directories(config)

    # Load data
    logger.info("Step 1: Loading dataset...")
    df = load_data(config)

    # Validate
    logger.info("Step 2: Validating dataset...")
    validation_report = validate_dataset(df, config)
    save_json(validation_report, f"{config['artifacts']['reports_dir']}/validation_report.json")

    # Clean
    logger.info("Step 3: Cleaning dataset...")
    df = clean_data(df, config)

    # Feature engineering
    logger.info("Step 4: Engineering features...")
    df = engineer_features(df, config)

    # Split
    logger.info("Step 5: Splitting dataset...")
    X_train, X_test, y_train, y_test = split_data(df, config)

    # Train
    logger.info("Step 6: Training models...")
    train_start = time.perf_counter()
    trained_models = train_models(X_train, y_train, config, model_config)
    train_duration = time.perf_counter() - train_start
    logger.info(f"Training took {train_duration:.2f}s")

    # Evaluate
    logger.info("Step 7: Evaluating models...")
    eval_results = evaluate_all_models(trained_models, X_test, y_test, config)

    # Compare
    logger.info("Step 8: Comparing models...")
    best_name, comparison = compare_models(eval_results, config)

    # Save best model
    logger.info("Step 9: Saving best model...")
    best_pipeline = trained_models[best_name]
    best_metrics = eval_results[best_name]
    model_path = save_model(best_pipeline, best_name, best_metrics, config)

    # Optional MLflow logging
    _try_mlflow_log(best_name, best_metrics, config, model_config)

    pipeline_duration = time.perf_counter() - pipeline_start
    logger.info("=" * 60)
    logger.info(f"Training complete! Best model: {best_name}")
    logger.info(f"Model saved to: {model_path}")
    logger.info(f"Total pipeline duration: {pipeline_duration:.2f}s")
    logger.info("=" * 60)

    return {
        "best_model": best_name,
        "model_path": model_path,
        "comparison": comparison,
        "metrics": best_metrics,
        "duration_seconds": round(pipeline_duration, 2),
    }
