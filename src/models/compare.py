"""Model comparison module."""
from src.utils.file_utils import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_METRICS = {
    "classification": "f1_score",
    "regression": "rmse",
}

LOWER_IS_BETTER = {"rmse", "mse", "mae"}


def compare_models(evaluation_results: dict, config: dict) -> tuple[str, dict]:
    """Compare models and select the best one."""
    problem_type = config["problem"]["type"]
    metric_name = DEFAULT_METRICS.get(problem_type, "f1_score")
    lower_better = metric_name in LOWER_IS_BETTER

    comparison = []
    for model_name, metrics in evaluation_results.items():
        score = metrics.get(metric_name, 0)
        comparison.append({"model_name": model_name, "metric": metric_name, "score": score})

    if not comparison:
        raise RuntimeError("No models to compare. Check that at least one model is enabled and trained.")

    comparison.sort(key=lambda x: x["score"], reverse=not lower_better)

    best = comparison[0]
    best_name = best["model_name"]

    report = {
        "comparison": comparison,
        "best_model": best_name,
        "best_metric": metric_name,
        "best_score": best["score"],
    }

    metrics_dir = config["artifacts"]["metrics_dir"]
    save_json(report, f"{metrics_dir}/model_comparison.json")

    logger.info(f"Best model: {best_name} ({metric_name}={best['score']:.4f})")
    return best_name, report
