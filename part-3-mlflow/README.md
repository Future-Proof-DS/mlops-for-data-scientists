# MLflow for Data Scientists: Experiment Tracking + Model Registry

This is Part 3 of [MLOps for Data Scientists](../README.md), a free 5-part course. Read the lesson: [Your Future Self Needs to Reproduce This: Experiment Tracking with MLflow](https://futureproofds.com/blog/mlops-for-data-scientists/3-experiment-tracking-mlflow).

You'll train a churn model, watch every run get logged to MLflow, register
model versions, and then promote and roll back a `@champion` without touching your
prediction code. Budget about **15 minutes**.

---

## Quick start

This project uses [uv](https://docs.astral.sh/uv/), the same tool as
[Part 1](https://futureproofds.com/blog/mlops-for-data-scientists/1-notebooks-dont-ship)
of this course. With `uv run`, you don't create or activate a virtual environment
yourself: uv reads `pyproject.toml`, builds an isolated environment, installs
dependencies, and caches it.

> **Don't have uv?** Install it in one line:
> `curl -LsSf https://astral.sh/uv/install.sh | sh`
> ([other platforms](https://docs.astral.sh/uv/getting-started/installation/)).

## The flow

### 1. Log a few training runs

Each run trains the model, logs its parameters and metrics, and registers a new
model version.

```bash
uv run scripts/train.py
uv run scripts/train.py --n-estimators 50 --max-depth 3
uv run scripts/train.py --n-estimators 500
```

### 2. See them in the MLflow UI

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open [http://localhost:5000](http://localhost:5000). Under **Experiments** you'll
see every run with its params and metrics, side by side. Under **Models** you'll
see `churn-predictor` with a version for each run.

### 3. Promote a version to champion (the hands-on)

Pick the version you like from the UI (say version 2) and make it the champion:

```bash
uv run scripts/promote.py --version 2
```

### 4. Predict from the champion

```bash
uv run scripts/predict.py
```

Notice `scripts/predict.py` never names a version, it loads
`models:/churn-predictor@champion`. Promote a different version and rerun it:
**same code, different model.** That decoupling is the whole point of the registry.
Rolling back a bad model becomes a one-line alias change instead of a redeploy.

## What goes where

```
.
├── src/my_ml_project/   # Your code (the src layout from Part 1)
│   ├── data.py          #   loads a synthetic churn dataset (swap for your own)
│   ├── features.py      #   feature engineering
│   └── train.py         #   the model (a plain, testable function)
├── scripts/             # Thin entry points
│   ├── train.py         #   train + log to MLflow + register a version
│   ├── promote.py       #   set the @champion alias (promote / roll back)
│   └── predict.py       #   load @champion and predict
├── pyproject.toml
└── uv.lock
```

## A note on storage

Both the experiment tracking and the model registry are backed by a local
`sqlite:///mlflow.db` file (created on first run, git-ignored). The plain `mlruns/`
file store tracks runs but does not support the registry, and sqlite gives you both
with zero setup. In a real team you'd point this at a shared database and object
store instead; nothing else about your code changes.
