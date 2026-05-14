# API Reference

## Base URL

```
http://localhost:8000
```

## Endpoints

### GET /health

Health check.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

### GET /model/info

Returns model metadata.

**Response:**
```json
{
  "model_name": "random_forest",
  "problem_type": "classification",
  "target_column": "churn",
  "trained_at": "2025-01-01T12:00:00+00:00",
  "metrics": {
    "accuracy": 0.85,
    "f1_score": 0.82
  }
}
```

### POST /predict

Single record prediction.

**Request:**
```json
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

### POST /predict/batch

Batch predictions.

**Request:**
```json
{
  "records": [
    {"tenure_months": 14, "monthly_charges": 79.99, "...": "..."},
    {"tenure_months": 48, "monthly_charges": 45.00, "...": "..."}
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {"prediction": 1, "prediction_label": "churn", "probability": 0.84},
    {"prediction": 0, "prediction_label": "not_churn", "probability": 0.92}
  ]
}
```

### POST /train

Trigger model training.

**Response:**
```json
{
  "status": "success",
  "best_model": "random_forest",
  "message": "Training complete. Best model: random_forest"
}
```
