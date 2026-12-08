"""Tests for the Part 2 prediction service, in the style of the Part 4 tests."""

from fastapi.testclient import TestClient

from my_ml_project.api.main import app
from my_ml_project.api.routes import to_risk_band

client = TestClient(app)


def test_predict_returns_a_probability_and_its_risk_band():
    response = client.post(
        "/predict",
        json={"age": 45, "income": 60000.0, "tenure_months": 24},
    )

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] == to_risk_band(body["churn_probability"])


def test_predict_rejects_a_missing_field():
    response = client.post("/predict", json={"age": 45, "income": 60000.0})

    assert response.status_code == 422


def test_predict_rejects_a_wrong_type():
    response = client.post(
        "/predict",
        json={"age": "old", "income": 60000.0, "tenure_months": 24},
    )

    assert response.status_code == 422


def test_risk_bands():
    assert to_risk_band(0.32) == "low"
    assert to_risk_band(0.33) == "medium"
    assert to_risk_band(0.65) == "medium"
    assert to_risk_band(0.66) == "high"
