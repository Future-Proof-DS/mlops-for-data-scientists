"""The FastAPI churn service. This is the artifact the CI/CD pipeline tests,
builds, and deploys.

Run it with:

    uv run uvicorn my_ml_project.api:app --reload
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from my_ml_project.schemas import PredictionRequest, PredictionResponse

app = FastAPI(title="Churn Prediction Service")

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_model.pkl"


@lru_cache
def get_model():
    """Load the model once, lazily, on the first prediction. Keeping it out of
    import time means /health (and the tests) work without a trained model."""
    return joblib.load(MODEL_PATH)


def to_risk_band(probability: float) -> str:
    if probability < 0.33:
        return "low"
    if probability < 0.66:
        return "medium"
    return "high"


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check. The CI pipeline smoke-tests this after building the image."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    model = get_model()
    # A DataFrame with the trained column names (avoids sklearn's feature-name warning).
    features = pd.DataFrame([request.model_dump()])
    probability = float(model.predict_proba(features)[0][1])
    return PredictionResponse(
        churn_probability=probability, risk_band=to_risk_band(probability)
    )
