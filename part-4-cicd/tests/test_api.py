"""Tests the CI pipeline runs. They cover the parts that don't need a trained
model, so they're fast and never flaky. The built container's /predict path is
covered separately by the smoke test in the build job."""

from fastapi.testclient import TestClient

from my_ml_project.api import app, to_risk_band
from my_ml_project.data import TARGET, load_data
from my_ml_project.features import build_features

client = TestClient(app)


def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_build_features_splits_off_target():
    X, y = build_features(load_data(n_rows=100))
    assert TARGET not in X.columns
    assert len(X) == len(y) == 100


def test_risk_bands():
    assert to_risk_band(0.1) == "low"
    assert to_risk_band(0.5) == "medium"
    assert to_risk_band(0.9) == "high"
