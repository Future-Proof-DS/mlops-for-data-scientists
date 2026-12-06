# Build the churn service image. The CI pipeline builds this and smoke-tests it.
FROM python:3.12-slim

# Install uv, the same tool used locally and in CI.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app
COPY . .

# Install dependencies from the lockfile (exact versions, no drift).
RUN uv sync --frozen --no-dev

# Train the model at build time so the image ships with something to serve.
RUN uv run scripts/train_model.py

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "my_ml_project.api:app", "--host", "0.0.0.0", "--port", "8000"]
