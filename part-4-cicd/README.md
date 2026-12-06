# CI/CD for Data Scientists: A Working Pipeline for an ML Service

This is Part 4 of [MLOps for Data Scientists](../README.md), a free 5-part course. Read the lesson: [Deployment Isn't a Moment, It's a Pipeline: Automating Your ML Rollouts](https://futureproofds.com/blog/mlops-for-data-scientists/4-cicd-for-ml).

It's a churn prediction service with a **working GitHub Actions pipeline**
already wired up. You don't write any YAML, you fork the course repo, turn Actions on, push a
commit that changes `part-4-cicd/`, and watch the pipeline go green. Budget about **10 minutes**.

---

## The hands-on: watch a real pipeline run

1. **Fork the [course repo](https://github.com/Future-Proof-DS/mlops-for-data-scientists)** to your own GitHub account.
2. On your fork, open the **Actions** tab and click **"I understand my workflows,
   enable them"** (GitHub disables Actions on forks until you opt in).
3. Make any small change inside `part-4-cicd/` (edit this README) and **push it to `main`**.
   The pipeline only runs when something in this folder changes.
4. Back in the **Actions** tab, watch the **Part 4 CI** run. You'll see three jobs go
   green in order: **test**, **build**, **deploy**.

That's it. You now have a pipeline that tests your code and builds your service on
every push, the safety net that separates "I have a model" from "my model reaches
users reliably."

> **Try breaking it on purpose:** change a test in `tests/test_api.py` so it
> fails, push, and watch the pipeline go red and tell you exactly which step
> broke. That's the moment CI stops feeling abstract.

## What the pipeline does

The workflow lives in [`.github/workflows/part-4-ci.yml`](../.github/workflows/part-4-ci.yml) at the top of the course repo:

- **test** installs the environment with `uv sync --frozen` (the exact locked
  versions), lints with ruff, and runs the tests.
- **build** builds the Docker image and **smoke-tests it**: it runs the container
  and confirms `/health` responds before calling the build good.
- **deploy** runs only on `main`. It's a **placeholder** (a no-op `echo`) so your
  fork goes green without any secrets. In a real project this pushes the image to
  a registry and rolls out the service, which is specific to where you deploy
  (Cloud Run, ECS, Kubernetes, Render, ...). Replace that step with your deploy
  command and add your secrets under **Settings -> Secrets and variables ->
  Actions**.

There's also [`.github/workflows/part-4-deploy-on-promote.yml`](../.github/workflows/part-4-deploy-on-promote.yml):
the ML-specific half. It redeploys when a new champion model is promoted in your
MLflow registry (Part 3), triggered by a `model-promoted` event. Same idea, no
code change when the model changes.

## Run it locally (optional)

This project uses [uv](https://docs.astral.sh/uv/).

```bash
uv run scripts/train_model.py                        # train the churn model
uv run uvicorn my_ml_project.api:app --reload        # serve it
uv run --all-extras pytest                           # run the tests CI runs
```

> **Don't have uv?** `curl -LsSf https://astral.sh/uv/install.sh | sh`
> ([other platforms](https://docs.astral.sh/uv/getting-started/installation/)).

## What goes where

```
../.github/workflows/              # at the top of the course repo
├── part-4-ci.yml                  # test -> build (+ smoke test) -> deploy
└── part-4-deploy-on-promote.yml   # redeploy when a model is promoted (repository_dispatch)

.
├── src/my_ml_project/         # the churn service (src layout from Part 1)
│   ├── api.py                 #   FastAPI app with /health and /predict
│   ├── schemas.py
│   ├── data.py / features.py / train.py
├── scripts/train_model.py     # trains + saves the model (also run in the Docker build)
├── tests/test_api.py          # what the CI 'test' job runs
├── Dockerfile                 # what the CI 'build' job builds
├── pyproject.toml
└── uv.lock
```
