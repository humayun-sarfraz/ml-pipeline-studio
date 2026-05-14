# ML Pipeline Studio

End-to-End Training, Evaluation & Prediction API

A reusable machine learning pipeline that handles the full workflow from raw dataset preparation to model training, evaluation, artifact saving, and prediction serving through a FastAPI API.

## Features

- YAML-based configuration system
- Dataset loading, validation, and cleaning
- Automated feature engineering
- sklearn Pipeline-based preprocessing
- Multi-model training and comparison
- Classification and regression support
- Model artifact saving with metadata
- FastAPI prediction API (single + batch)
- Dockerized deployment
- Modular, testable architecture

## Default Use Case

**Customer Churn Prediction** — predicts whether a customer is likely to churn based on tenure, charges, contract type, support tickets, and more.

## Tech Stack

- Python 3.11+
- Pandas / NumPy
- scikit-learn
- FastAPI / Uvicorn
- Pydantic
- joblib
- PyYAML
- Docker / Docker Compose

## Project Structure

```
ml-pipeline-studio/
├── configs/
│   ├── config.yaml              # Main configuration
│   └── model_config.yaml        # Model hyperparameters
├── data/
│   └── raw/
│       └── sample_churn_data.csv
├── artifacts/
│   ├── models/                  # Saved model + metadata
│   ├── metrics/                 # Evaluation metrics
│   └── reports/                 # Validation reports
├── src/
│   ├── config.py                # Config loader
│   ├── data/                    # Loading, validation, cleaning, splitting
│   ├── features/                # Feature engineering, preprocessing
│   ├── models/                  # Training, evaluation, comparison, saving
│   ├── pipeline/                # Training & prediction orchestrators
│   └── utils/                   # Logger, file utils, metrics
├── api/
│   ├── main.py                  # FastAPI application
│   ├── schemas.py               # Pydantic models
│   └── services.py              # Service layer
├── scripts/
│   ├── train_model.py           # Training script
│   ├── evaluate_model.py        # Evaluation script
│   └── run_api.py               # API launcher
├── tests/
│   ├── test_data_validation.py
│   ├── test_training_pipeline.py
│   └── test_prediction_api.py
├── docs/
│   ├── architecture.md
│   ├── training-guide.md
│   ├── api-reference.md
│   └── customization-guide.md
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train a Model

```bash
python scripts/train_model.py --config configs/config.yaml --model-config configs/model_config.yaml
```

This will:
1. Load and validate the sample churn dataset
2. Clean data and engineer features
3. Train Logistic Regression, Random Forest, and Gradient Boosting
4. Evaluate all models and select the best one
5. Save the model pipeline and metrics to `artifacts/`

### Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Or:

```bash
python scripts/run_api.py
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Make a Prediction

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

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "tenure_months": 14,
        "monthly_charges": 79.99,
        "total_charges": 1100.50,
        "contract_type": "Month-to-month",
        "payment_method": "Credit card",
        "internet_service": "Fiber optic",
        "support_tickets": 3,
        "usage_frequency": "High",
        "is_active": 1
      }
    ]
  }'
```

## Docker

### Build and Run

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000`.

### Train Inside Docker

```bash
docker compose exec ml-api python scripts/train_model.py
```

## Configuration

### Main Config (`configs/config.yaml`)

| Key | Description |
|-----|-------------|
| `dataset.path` | Path to CSV dataset |
| `dataset.target_column` | Target variable name |
| `dataset.id_columns` | Columns to exclude from features |
| `problem.type` | `classification` or `regression` |
| `split.test_size` | Test set proportion (0.0–1.0) |
| `split.stratify` | Stratified split for classification |
| `preprocessing.*` | Toggle missing value handling, scaling, encoding |
| `model.selected` | Default model selection |

### Model Config (`configs/model_config.yaml`)

Enable/disable models and set hyperparameters. Supports:
- Logistic Regression
- Random Forest (Classifier/Regressor)
- Gradient Boosting (Classifier/Regressor)
- Linear Regression

## Customizing for Another Dataset

1. Place your CSV in `data/raw/`
2. Update `configs/config.yaml` with your dataset path, target column, and ID columns
3. Set `problem.type` to `classification` or `regression`
4. Add custom features in `src/features/feature_engineering.py`
5. Enable appropriate models in `configs/model_config.yaml`
6. Run training: `python scripts/train_model.py`

See [docs/customization-guide.md](docs/customization-guide.md) for details.

## Metrics

### Classification
- **Accuracy** — Overall correct predictions
- **Precision** — True positives / (True positives + False positives)
- **Recall** — True positives / (True positives + False negatives)
- **F1 Score** — Harmonic mean of precision and recall (used for model selection)
- **ROC AUC** — Area under the ROC curve
- **Confusion Matrix** — Detailed prediction breakdown

### Regression
- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error (used for model selection)
- **R² Score** — Coefficient of determination

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/model/info` | Model metadata and metrics |
| POST | `/predict` | Single record prediction |
| POST | `/predict/batch` | Batch predictions |
| POST | `/train` | Trigger model training |

See [docs/api-reference.md](docs/api-reference.md) for full request/response examples.

## Testing

```bash
pytest tests/ -v
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No model loaded" on API | Train a model first: `python scripts/train_model.py` |
| "Dataset not found" | Check `dataset.path` in `configs/config.yaml` |
| "Target column not found" | Verify `target_column` matches a column in your CSV |
| Import errors | Run from project root directory |
| Docker build fails | Ensure Docker is installed and running |

## Future Improvements

- MLflow experiment tracking
- PostgreSQL dataset loading
- Feature store support
- Model monitoring and drift detection
- Scheduled retraining
- CI/CD deployment pipeline
- Authentication for prediction API
- Cloud deployment (AWS/GCP/Azure)
- Batch inference jobs
- Model registry
- Kubernetes deployment
- A/B testing support

## License

MIT
