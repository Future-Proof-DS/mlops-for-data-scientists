"""Load whatever model is currently @champion and make a prediction.

    uv run scripts/predict.py

Notice this script never names a version. It asks the registry for @champion.
Promote a different version with scripts/promote.py and rerun this: same code,
different model. That decoupling is what the registry buys you.
"""

from __future__ import annotations

import mlflow
import pandas as pd

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_URI = "models:/churn-predictor@champion"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(MODEL_URI)

    customer = pd.DataFrame([{"age": 34, "income": 38000.0, "tenure_months": 4}])
    probability = float(model.predict_proba(customer)[0][1])

    print(f"Customer: {customer.to_dict('records')[0]}")
    print(f"Champion model churn probability: {probability:.3f}")


if __name__ == "__main__":
    main()
