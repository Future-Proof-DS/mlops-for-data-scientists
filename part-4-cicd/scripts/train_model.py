"""Train the churn model and save it. The Dockerfile runs this at build time so
the container ships with a model to serve.

    uv run scripts/train_model.py
"""

from __future__ import annotations

from pathlib import Path

import joblib

from my_ml_project.data import load_data
from my_ml_project.train import train_model

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    df = load_data()
    model = train_model(df)
    MODELS_DIR.mkdir(exist_ok=True)
    out_path = MODELS_DIR / "churn_model.pkl"
    joblib.dump(model, out_path)
    print(f"Model trained and saved to {out_path}")


if __name__ == "__main__":
    main()
