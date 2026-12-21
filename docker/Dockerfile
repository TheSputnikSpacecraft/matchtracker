# The live demo on the CPU: docker compose up (see the README).
# Data and weights are mounted at run time, never copied into the image: SoccerNet-trained
# weights may not be shared, and the videos are large.

# 1. Build the website.
FROM node:24-slim AS site
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 2. The Python service, with CPU-only PyTorch (pyproject.toml pins the CPU wheel index).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
# OpenCV needs these shared libraries even in its headless build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra vision --no-install-project
COPY src/ src/
COPY configs/ configs/
RUN uv sync --frozen --no-dev --extra vision
COPY --from=site /frontend/dist frontend/dist
# Run as a normal user, not root.
RUN useradd --create-home app && mkdir -p data weights && chown app data weights
USER app
ENV PATH=/opt/venv/bin:$PATH YOLO_CONFIG_DIR=/tmp/ultralytics HF_HOME=/tmp/huggingface
EXPOSE 8000
CMD ["python", "-m", "matchtracker.api", "--host", "0.0.0.0", "--port", "8000"]
