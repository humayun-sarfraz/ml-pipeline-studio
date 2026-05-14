"""Tests for the prediction API."""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    # Ensure model is trained
    from src.pipeline.training_pipeline import run_training_pipeline
    from api.services import load_prediction_pipeline
    if not os.path.exists("artifacts/models/best_model.joblib"):
        run_training_pipeline()
    load_prediction_pipeline()
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_model_info(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data


def test_predict(client):
    payload = {
        "tenure_months": 14,
        "monthly_charges": 79.99,
        "total_charges": 1100.50,
        "contract_type": "Month-to-month",
        "payment_method": "Credit card",
        "internet_service": "Fiber optic",
        "support_tickets": 3,
        "usage_frequency": "High",
        "is_active": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data


def test_predict_batch(client):
    payload = {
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
                "is_active": 1,
            },
            {
                "tenure_months": 48,
                "monthly_charges": 45.00,
                "total_charges": 2160.00,
                "contract_type": "Two year",
                "payment_method": "Bank transfer",
                "internet_service": "DSL",
                "support_tickets": 0,
                "usage_frequency": "Low",
                "is_active": 1,
            },
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 2
