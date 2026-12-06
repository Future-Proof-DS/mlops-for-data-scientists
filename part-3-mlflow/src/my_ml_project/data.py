"""Data loading and cleaning.

Generates a small synthetic churn dataset so the repo runs out of the box.
Swap this out for your own data (a file in data/, a database, an API).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "churned"


def load_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Return a clean, model-ready churn DataFrame."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=n_rows),
            "income": rng.normal(60_000, 15_000, size=n_rows).round(2),
            "tenure_months": rng.integers(1, 72, size=n_rows),
        }
    )
    # Bake in a signal: newer, lower-income customers churn more.
    churn_signal = (df["tenure_months"] < 12) | (df["income"] < 45_000)
    df[TARGET] = (churn_signal & (rng.random(n_rows) < 0.8)).astype(int)
    return df
