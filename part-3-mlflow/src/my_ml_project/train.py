"""Training logic (the real work, kept out of the thin script)."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 200,
    max_depth: int | None = None,
) -> RandomForestClassifier:
    """Fit and return a churn model."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X, y)
    return model
