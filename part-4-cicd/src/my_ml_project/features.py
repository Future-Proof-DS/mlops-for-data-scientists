"""Feature engineering: plain, testable functions."""

from __future__ import annotations

import pandas as pd

from my_ml_project.data import TARGET


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a raw DataFrame into a feature matrix X and target y."""
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    return X, y
