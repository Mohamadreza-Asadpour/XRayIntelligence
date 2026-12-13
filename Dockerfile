# MedVision AI backend image (CPU-first).
# Build:  docker build -t medvision-backend .
# Run:    docker run -p 8000:8000 -v medvision-artifacts:/app/artifacts medvision-backend
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies (OpenCV/Pillow runtime libs).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU wheels first (much smaller than CUDA defaults).
COPY pyproject.toml README.md ./
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-deps .

# Application code.
COPY app ./app
COPY training ./training
COPY configs ./configs
COPY scripts ./scripts
COPY reports ./reports

# Non-root runtime user; artifacts volume is writable by it.
RUN useradd --create-home --shell /bin/bash medvision \
    && mkdir -p /app/artifacts && chown -R medvision:medvision /app
USER medvision

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
