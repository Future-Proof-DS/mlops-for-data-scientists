"""Train the churn model, log the run to MLflow, and register the model.

    uv run scripts/train.py
    uv run scripts/train.py --n-estimators 50 --max-depth 3

Run it a few times with different settings to build up several runs and model
versions. Then open the MLflow UI to see them:

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import argparse

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from my_ml_project.data import load_data
from my_ml_project.features import build_features
from my_ml_project.train import train_model

# A local sqlite file backs both the tracking store and the model registry.
# (The plain mlruns/ file store does not support the registry; sqlite does, with
# zero setup.)
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "churn"
MODEL_NAME = "churn-predictor"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run():
        params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth}
        mlflow.log_params(params)

        model = train_model(X_train, y_train, **params)

        preds = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1": f1_score(y_test, preds),
        }
        mlflow.log_metrics(metrics)

        # Log the model AND register a new version in one call.
        mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME
        )

    print(f"Logged a run with {params} -> {metrics}")
    print(f"Registered a new version of '{MODEL_NAME}'.")


if __name__ == "__main__":
    main()
