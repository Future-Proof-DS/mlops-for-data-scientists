# Monitoring and Drift Detection: Hands-On Notebook

This is Part 5 of [MLOps for Data Scientists](../README.md), a free 5-part course. Read the lesson: [How to Know If Your Deployed Model Is Actually Still Working](https://futureproofds.com/blog/mlops-for-data-scientists/5-monitoring-in-production).

## What is in this folder

One notebook, `monitoring_and_drift_detection.ipynb`. It simulates a churn model's data, uses [Evidently](https://www.evidentlyai.com/) to produce a data drift report, simulates drift in the inputs and in the model's predictions, and reads the drift result in code so it can become a pass/fail check.

## Run it in Colab

[Open the notebook in Colab](https://colab.research.google.com/drive/1XdVH-oqRmx3EE5U6QAPrHNEZnhrjzZPL?usp=sharing).

## Run it locally

With [uv](https://docs.astral.sh/uv/), from this folder:

```bash
uv run --with jupyter --with evidently --with pip jupyter lab monitoring_and_drift_detection.ipynb
```

Then run the cells top to bottom. The notebook's first cell runs `pip install evidently`; `--with pip` keeps that install inside the same throwaway environment.
