<div align="center">
  <h1>MLOps for Data Scientists</h1>
  <p>A free, hands-on MLOps mini course for data scientists. Five parts with working code: project structure with uv, model serving with FastAPI + Docker, experiment tracking with MLflow, CI/CD with GitHub Actions, and model monitoring with Evidently.</p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/uv-package%20manager-purple.svg" alt="uv">
  <img src="https://img.shields.io/badge/FastAPI-service-green.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-container-blue.svg" alt="Docker">
  <img src="https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-orange.svg" alt="MLflow">
  <img src="https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-black.svg" alt="GitHub Actions">
  <img src="https://img.shields.io/badge/Mini%20course-Free%2C%205%20parts-brightgreen.svg" alt="Free, 5 parts">
</p>

<p align="center">
  <img src="static/course-architecture.png" alt="MLOps for Data Scientists, a free mini course in 5 parts. Architecture: a structured ML project on your laptop logs training runs to an MLflow model registry, a GitHub Actions CI/CD pipeline tests, builds and deploys a container image, a FastAPI prediction service runs in production, and an Evidently drift report feeds back into retraining or rolling back the champion model. Solid boxes are built in the course, dashed ones are the production step the lessons explain." width="900">
</p>

## About this course

Most ML courses stop at the trained model. These five parts pick up there: structuring the project, serving it, tracking runs, automating deploys, and watching it once real traffic hits.

Each part has a written lesson and working code in this repo. Read the lesson, then run the code for that part.

## Why this course exists

Building a model is the part most data scientists already know how to do. What's harder to learn is everything around it: how the model gets served, how it gets deployed, and how you know when it has stopped working.

The job market has caught up with that. Across 6k+ data scientist job postings from 2025 to 2026, [45% ask for production skills](https://ai-in-ds.streamlit.app/), and you can read it in the postings themselves:

> "Own the full model lifecycle... refusing a 'build and forget' mentality."
> [Lyft, Senior Data Scientist posting](https://archive.ph/WIWuH)

> "Lead the full modeling lifecycle end to end: problem framing, feature engineering, model development, experimentation, deployment, monitoring/drift detection, and explainability."
> [Pinterest, Staff Data Scientist posting](https://archive.ph/KZ7G3)

> "Deploy, maintain and monitor models in production."
> [Robinhood, Staff Data Scientist, ML posting](https://archive.ph/dLq8u)

Most of us learn this side of the work on the job, usually after something has gone wrong. I built this mini course so you can learn it before that. More about me [below](#about-the-author).

## Who this is for

- You can train a solid model, but you freeze the moment someone says "now ship it."
- You want to get models out of the notebook the right way, into something another system can actually call.
- You keep hearing "MLOps," "Docker," "CI/CD," and "drift," and want to see how they fit together, with the code to match.
- You want the part of the job that makes you harder to replace: owning the model past the deploy step.

## Course path

| Part | Topic | Lesson | Code |
|------|-------|--------|------|
| [**Part 1**](#part-1-ml-project-structure-with-uv) | ML project structure and environments with uv | [Notebooks Don't Ship: How to Structure Your ML Project So It Can Reach Production](https://futureproofds.com/blog/mlops-for-data-scientists/1-notebooks-dont-ship?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) | [part-1-project-structure](part-1-project-structure) |
| [**Part 2**](#part-2-model-serving-with-fastapi--docker) | Model serving with FastAPI + Docker | [How to Actually Ship Your Model: FastAPI + Docker for Data Scientists](https://futureproofds.com/blog/mlops-for-data-scientists/2-ship-with-fastapi-docker?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) | [part-2-fastapi-docker](part-2-fastapi-docker) |
| [**Part 3**](#part-3-experiment-tracking-and-model-registry-with-mlflow) | Experiment tracking and model registry with MLflow | [Your Future Self Needs to Reproduce This: Experiment Tracking with MLflow](https://futureproofds.com/blog/mlops-for-data-scientists/3-experiment-tracking-mlflow?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) | [part-3-mlflow](part-3-mlflow) |
| [**Part 4**](#part-4-cicd-for-machine-learning-with-github-actions) | CI/CD for machine learning with GitHub Actions | [Deployment Isn't a Moment, It's a Pipeline: Automating Your ML Rollouts](https://futureproofds.com/blog/mlops-for-data-scientists/4-cicd-for-ml?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) | [part-4-cicd](part-4-cicd) |
| [**Part 5**](#part-5-model-monitoring-and-data-drift-detection) | Model monitoring and data drift with Evidently | [How to Know If Your Deployed Model Is Actually Still Working](https://futureproofds.com/blog/mlops-for-data-scientists/5-monitoring-in-production?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) | [part-5-monitoring](part-5-monitoring) |

## Quick start

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/getting-started/installation/), the package manager every part uses
- Docker, for the container steps in Parts 2 and 4
- A GitHub account, to watch the Part 4 pipeline run on your own fork

### Get started

```bash
# 1. Clone the course
git clone https://github.com/Future-Proof-DS/mlops-for-data-scientists.git
cd mlops-for-data-scientists

# 2. Enter the part you are working on
cd part-1-project-structure

# 3. Install its dependencies
uv sync
```

Each part is its own small project with its own `pyproject.toml` and `uv.lock`. Every folder has a README with the exact steps for that part.

---

## Part 1: ML project structure with uv

**Start here.** Why notebooks stall at the prototype line, and the scripts-first structure, locked dependencies, and isolated environment (uv) that make a project reproducible anywhere.

### What you learn

- Why your notebook is the workshop, not the product
- What a production-ready project structure looks like
- How to set it all up in one command with uv

<p align="center">
  <img src="static/part-1-from-notebook-to-production.webp" alt="From notebook to production: a Jupyter notebook on the left becomes a structured ML project on the right" width="800">
</p>

### In this folder

[`part-1-project-structure/`](part-1-project-structure) is a production-minded ML project template. The ML code is intentionally stubs, so you fill it in with your own project.

```bash
cd part-1-project-structure
uv sync
uv run pytest
uv run ruff check .
```

### Read the lesson

[Notebooks Don't Ship: How to Structure Your ML Project So It Can Reach Production](https://futureproofds.com/blog/mlops-for-data-scientists/1-notebooks-dont-ship?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists). The lesson includes a short video walkthrough of the template.

---

## Part 2: Model serving with FastAPI + Docker

**Building on Part 1's structure:** wrap your model in a FastAPI service and package it with Docker so it runs the same on a server as on your laptop.

### What you learn

- When you actually need to serve a model: batch versus real-time inference
- Request and response shapes with Pydantic, and a `/predict` endpoint
- Hardening the service: logging, explicit errors, a health check
- Packaging it with a Dockerfile and Docker Compose

<p align="center">
  <img src="static/part-2-fastapi-endpoints.webp" alt="FastAPI endpoints, the big picture: a client sends a request, FastAPI runs your model and returns a response" width="800">
</p>

### In this folder

[`part-2-fastapi-docker/`](part-2-fastapi-docker) is a hands-on exercise: a working churn prediction service where you add the health check yourself.

```bash
cd part-2-fastapi-docker
uv run scripts/train_model.py
uv run fastapi dev src/my_ml_project/api/main.py

# in a second terminal
uv run client/call_predict.py
```

### Read the lesson

[How to Actually Ship Your Model: FastAPI + Docker for Data Scientists](https://futureproofds.com/blog/mlops-for-data-scientists/2-ship-with-fastapi-docker?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists). The lesson includes a short video walkthrough of the repo.

---

## Part 3: Experiment tracking and model registry with MLflow

**Building on Part 2's model:** track every run with MLflow and use the model registry to promote or roll back versions without touching your service code.

### What you learn

- Why "which model is in production?" is hard to answer without tracking
- Logging params, metrics and the model for every training run
- Registering model versions
- Aliases: how you decide which version is "production"

<p align="center">
  <img src="static/part-3-mlflow-model-registry.webp" alt="The MLflow model registry showing three versions of the churn predictor, with the champion alias on version 2" width="800">
</p>

### In this folder

[`part-3-mlflow/`](part-3-mlflow) logs a few training runs, shows them in the MLflow UI, promotes one version to champion, and predicts from it.

```bash
cd part-3-mlflow
uv run scripts/train.py
uv run scripts/train.py --n-estimators 50 --max-depth 3
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run scripts/promote.py --version 2
uv run scripts/predict.py
```

### Read the lesson

[Your Future Self Needs to Reproduce This: Experiment Tracking with MLflow](https://futureproofds.com/blog/mlops-for-data-scientists/3-experiment-tracking-mlflow?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists)

---

## Part 4: CI/CD for machine learning with GitHub Actions

**Building on Parts 2 and 3:** build a CI/CD pipeline with GitHub Actions that tests, builds, and deploys automatically, even when a new model is promoted.

### What you learn

- Why manual deployment breaks
- What CI/CD is, in ML terms
- Writing a CI workflow that tests the code and builds the container
- Adding CD, and triggering a deploy when a model gets promoted

<p align="center">
  <img src="static/part-4-cicd-pipeline.png" alt="The CI/CD pipeline: test, then build, then deploy" width="800">
</p>

### In this folder

[`part-4-cicd/`](part-4-cicd) is the churn service with tests and a Dockerfile. Its pipeline lives in [`.github/workflows/`](.github/workflows): fork this repo, push a change inside `part-4-cicd/`, and watch the jobs run.

```bash
cd part-4-cicd
uv run scripts/train_model.py
uv run uvicorn my_ml_project.api:app --reload
uv run --all-extras pytest
```

### Read the lesson

[Deployment Isn't a Moment, It's a Pipeline: Automating Your ML Rollouts](https://futureproofds.com/blog/mlops-for-data-scientists/4-cicd-for-ml?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists)

---

## Part 5: Model monitoring and data drift detection

**Building on everything so far:** the four layers of monitoring, data-vs-model drift detection with Evidently, and how to retrain or roll back when quality slips.

### What you learn

- The four layers of ML monitoring
- Data drift, prediction drift and concept drift
- The ground truth problem: measuring actual quality
- When drift shows up: retraining and rollback

<p align="center">
  <img src="static/part-5-four-layers-of-monitoring.png" alt="The four layers of ML monitoring: service health, inputs, predictions and actual quality" width="800">
</p>

### In this folder

[`part-5-monitoring/`](part-5-monitoring) is a notebook that builds a drift report with Evidently. Open it in Colab or run it locally, as its README shows.

### Read the lesson

[How to Know If Your Deployed Model Is Actually Still Working](https://futureproofds.com/blog/mlops-for-data-scientists/5-monitoring-in-production?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists)

---

## Reference

### The stack

| Tool | What it does in this course | Part |
|------|-----------------------------|------|
| [uv](https://docs.astral.sh/uv/) | Environments and locked dependencies | 1 to 4 |
| [FastAPI](https://fastapi.tiangolo.com/) | Serves the model over HTTP | 2, 4 |
| [Docker](https://docs.docker.com/) | Packages the service into a container | 2, 4 |
| [MLflow](https://mlflow.org/) | Experiment tracking and the model registry | 3 |
| [GitHub Actions](https://docs.github.com/actions) | Runs the test, build and deploy pipeline | 4 |
| [Evidently](https://www.evidentlyai.com/) | Drift reports | 5 |
| pytest and ruff | Tests and linting | 1, 4 |

### Repo structure

```
mlops-for-data-scientists/
├── part-1-project-structure/   # the ML project template
├── part-2-fastapi-docker/      # the churn prediction service
├── part-3-mlflow/              # tracking runs and the model registry
├── part-4-cicd/                # the service with tests and a Dockerfile
├── part-5-monitoring/          # the drift detection notebook
├── .github/workflows/          # the pipelines for Parts 1 and 4
└── static/                     # the diagrams on this page
```

## This course is free

Everything here is free: the lessons, the code and the diagrams. Go through it at your own pace, on your own or with a few colleagues. Every part runs on your own laptop.

My goal is to keep it completely free, because I think a lot of data scientists would benefit from it. Nothing is held back.

If you would rather go further with support, the [ML in Production bootcamp](https://futureproofds.com/ml-in-production?utm_source=github&utm_medium=readme&utm_campaign=andres_vourakis_github&utm_content=mlops_for_data_scientists) is where you build the full system live, with mentorship when you get stuck, the accountability to keep moving, and a community of peers building alongside you.

## About the author

<img src="static/andres-vourakis.jpg" alt="Andres Vourakis" width="120" align="left">

**Hi, I'm [Andres Vourakis](https://www.linkedin.com/in/andresvourakis/).**
Data Scientist at Spotify (Consultant) and founder of Future Proof Data Science, with 8+ years in tech and applied AI/ML.

<br clear="left">

For most of my career, the hard part was never the modeling. It was everything after: getting a model out of my notebook and into production where people could actually use it.

I learned that side the hard way, on real systems at real companies: structuring projects, wrapping models in services, containerizing them, automating deployments, and keeping an eye on them once they were live. Since then I've shipped ML and AI systems to production.

This free course is the map I wish someone had handed me when I started.

## License

MIT License. See [LICENSE](LICENSE) for details.
