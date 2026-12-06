"""Training logic (the model, kept as a plain function)."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

from my_ml_project.features import build_features


def train_model(df: pd.DataFrame) -> LogisticRegression:
    """Fit and return a churn model."""
    X, y = build_features(df)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model
