<div align="center">

# ML Pipeline Studio

**End-to-End Training, Evaluation & Prediction API**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-9%20passed-brightgreen.svg)]()

A production-ready, modular machine learning pipeline that handles the full workflow from raw data to model serving through a REST API.

[Getting Started](#getting-started) |
[API Reference](#api-endpoints) |
[Docker](#docker) |
[Documentation](docs/)

</div>

---

## Overview

ML Pipeline Studio is a reusable ML engineering framework designed for real-world tabular data problems. It goes beyond notebook experimentation by providing a structured, configurable, and deployable pipeline.

**Default use case:** Customer Churn Prediction

**Adaptable to:** Binary classification, multi-class classification, regression, and any tabular ML problem (fraud detection, lead scoring, sentiment analysis, etc.)

### Key Features

| Feature | Description |
|---------|-------------|
| **YAML Configuration** | No hardcoded paths or parameters |
| **Data Validation** | Schema checks, missing values, outlier detection, class imbalance warnings |
| **Feature Engineering** | Pluggable, domain-specific feature creation |
| **sklearn Pipelines** | Preprocessing + model saved together for consistent inference |
| **Multi-Model Training** | Train and compare multiple algorithms automatically |
| **REST API** | FastAPI with single/batch prediction, health checks, CORS |
| **Docker Ready** | One command to build and deploy |
| **MLflow Support** | Optional experiment tracking via environment variable |

---

## Architecture

```
Raw Data --> Validation --> Cleaning --> Feature Engineering --> Preprocessing
    --> Train/Test Split --> Model Training --> Evaluation --> Comparison
        --> Save Best Model --> FastAPI Serving
```

<details>
<summary><strong>Project Structure</strong></summary>

```
ml-pipeline-studio/
├── configs/
│   ├── config.yaml              # Dataset, split, preprocessing settings
│   └── model_config.yaml        # Model hyperparameters
├── data/
│   └── raw/
│       └── sample_churn_data.csv # 200-row synthetic dataset
├── artifacts/
│   ├── models/                  # Saved model pipeline + metadata
│   ├── metrics/                 # Per-model and comparison metrics
│   └── reports/                 # Validation reports
├── src/
│   ├── config.py                # YAML config loader
│   ├── data/                    # load, validate, clean, split
│   ├── features/                # feature engineering, preprocessing
│   ├── models/                  # train, evaluate, compare, save, load
│   ├── pipeline/                # training & prediction orchestrators
│   └── utils/                   # logger, file utils, metrics
├── api/
│   ├── main.py                  # FastAPI application
│   ├── schemas.py               # Pydantic request/response models
│   └── services.py              # Model lifecycle management
├── scripts/
│   ├── train_model.py           # CLI training script
│   ├── evaluate_model.py        # CLI evaluation script
│   └── run_api.py               # API launcher
├── tests/                       # pytest test suite
├── docs/                        # Architecture, guides, API reference
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
├── LICENSE
├── CONTRIBUTING.md
└── .env.example
```

</details>

---

## Getting Started

### Prerequisites

- Python 3.11+
- pip
- Docker (optional)

### Installation

```bash
git clone https://github.com/humayun-sarfraz/ml-pipeline-studio.git
cd ml-pipeline-studio
pip install -r requirements.txt
```

### Train a Model

```bash
python scripts/train_model.py --config configs/config.yaml --model-config configs/model_config.yaml
```

**What happens:**
1. Loads and validates the sample churn dataset (200 rows)
2. Cleans data, engineers features (`charges_per_tenure`, `has_support_issues`, etc.)
3. Trains Logistic Regression, Random Forest, and Gradient Boosting
4. Evaluates all models and selects the best by F1 score
5. Saves model pipeline and metrics to `artifacts/`

### Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check with model status |
| `GET` | `/model/info` | Model metadata and metrics |
| `GET` | `/model/validation` | Dataset validation report |
| `POST` | `/predict` | Single record prediction |
| `POST` | `/predict/batch` | Batch predictions (up to 1000) |
| `POST` | `/train` | Trigger model training |

### Example: Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 14,
    "monthly_charges": 79.99,
    "total_charges": 1100.50,
    "contract_type": "Month-to-month",
    "payment_method": "Credit card",
    "internet_service": "Fiber optic",
    "support_tickets": 3,
    "usage_frequency": "High",
    "is_active": 1
  }'
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "churn",
  "probability": 0.84,
  "model_version": "2025-01-01T12:00:00+00:00"
}
```

### Example: Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"records": [{"tenure_months": 14, "monthly_charges": 79.99, "total_charges": 1100.50, "contract_type": "Month-to-month", "payment_method": "Credit card", "internet_service": "Fiber optic", "support_tickets": 3, "usage_frequency": "High", "is_active": 1}]}'
```

See [docs/api-reference.md](docs/api-reference.md) for complete endpoint documentation.

---

## Docker

```bash
# Build and run
docker compose up --build

# Train inside container
docker compose exec ml-api python scripts/train_model.py
```

The API runs at `http://localhost:8000` with health checks, non-root user, and resource limits built in.

---

## Configuration

### Main Config (`configs/config.yaml`)

| Key | Description |
|-----|-------------|
| `dataset.path` | Path to CSV dataset |
| `dataset.target_column` | Target variable name |
| `dataset.id_columns` | Columns to exclude from features |
| `problem.type` | `classification` or `regression` |
| `split.test_size` | Test set proportion (0.0-1.0) |
| `split.stratify` | Stratified split for classification |
| `preprocessing.*` | Toggle missing value handling, scaling, encoding |

### Model Config (`configs/model_config.yaml`)

Enable/disable models and tune hyperparameters:

| Classification | Regression |
|---------------|------------|
| Logistic Regression | Linear Regression |
| Random Forest Classifier | Random Forest Regressor |
| Gradient Boosting Classifier | Gradient Boosting Regressor |

---

## Adapting to Your Dataset

1. Place your CSV in `data/raw/`
2. Update `configs/config.yaml` with your dataset path, target column, and ID columns
3. Set `problem.type` to `classification` or `regression`
4. Add custom features in `src/features/feature_engineering.py`
5. Enable appropriate models in `configs/model_config.yaml`
6. Run: `python scripts/train_model.py`

See [docs/customization-guide.md](docs/customization-guide.md) for detailed instructions.

---

## Evaluation Metrics

<table>
<tr><th>Classification</th><th>Regression</th></tr>
<tr><td>

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision | Positive predictive value |
| Recall | Sensitivity / true positive rate |
| F1 Score | Harmonic mean (model selection) |
| ROC AUC | Area under ROC curve |

</td><td>

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root MSE (model selection) |
| R2 | Coefficient of determination |

</td></tr>
</table>

---

## Testing

```bash
pytest tests/ -v
```

| Test Suite | Coverage |
|-----------|----------|
| `test_data_validation.py` | Dataset validation, edge cases |
| `test_training_pipeline.py` | End-to-end training, artifact creation |
| `test_prediction_api.py` | All API endpoints |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No model loaded" on API | Train a model first: `python scripts/train_model.py` |
| "Dataset not found" | Check `dataset.path` in `configs/config.yaml` |
| "Target column not found" | Verify `target_column` matches a column in your CSV |
| Import errors | Run from the project root directory |
| Docker build fails | Ensure Docker is installed and running |

---

## Roadmap

- [ ] MLflow experiment tracking
- [ ] PostgreSQL data source support
- [ ] Feature store integration
- [ ] Model monitoring & drift detection
- [ ] Scheduled retraining
- [ ] CI/CD deployment pipeline
- [ ] API authentication (JWT/API keys)
- [ ] Cloud deployment (AWS/GCP/Azure)
- [ ] Kubernetes deployment
- [ ] Model registry
- [ ] A/B testing support

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built by [Humayun Sarfraz](https://github.com/humayun-sarfraz)**

</div>
