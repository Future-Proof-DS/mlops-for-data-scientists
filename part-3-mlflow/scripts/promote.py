"""Promote a model version to @champion (or roll back to an older one).

    uv run scripts/promote.py --version 2

This is the whole point of the registry: your service loads
`models:/churn-predictor@champion`, so promoting a new model or rolling back to
an old one is a one-line alias change, no code edit and no redeploy.
"""

from __future__ import annotations

import argparse

import mlflow

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "churn-predictor"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True, help="model version to promote")
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(
        name=MODEL_NAME, alias="champion", version=str(args.version)
    )

    print(f"'{MODEL_NAME}' version {args.version} is now @champion.")


if __name__ == "__main__":
    main()
