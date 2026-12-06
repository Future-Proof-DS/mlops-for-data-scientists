"""Pydantic request/response models for the prediction service."""

from pydantic import BaseModel


class PredictionRequest(BaseModel):
    age: int
    income: float
    tenure_months: int


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_band: str
