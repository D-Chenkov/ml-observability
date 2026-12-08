FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GIT_PYTHON_REFRESH=quiet

# System packages for container healthchecks and minimal runtime tooling
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast deterministic dependency installation
COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /usr/local/bin/uv

WORKDIR /app

COPY requirements.txt ./
RUN uv pip install --system --no-cache -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN uv pip install --system --no-cache --no-deps .

# Create non-root runtime user and pre-own shared mount directories
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/reports /mlflow/artifacts \
    && chown -R appuser:appuser /app /mlflow

USER appuser
