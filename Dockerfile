# =========================================================================
# DocuForge AI — Production Multi-Stage Containerfile
# Built for High-Throughput (30k docs/day), Zero-Cloud LLM On-Premise Execution
# =========================================================================

# Stage 1: Frontend Vite Builder
FROM node:22-slim AS frontend-builder

WORKDIR /frontend

COPY package.json package-lock.json ./
RUN npm ci

COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src
RUN npm run build


# Stage 2: Python Dependency Builder
FROM python:3.11-slim-bookworm AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt


# Stage 3: Production Runtime Appliance
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app \
    PORT=8000 \
    ENVIRONMENT=production \
    WEB_CONCURRENCY=4

WORKDIR /app

# Install native system dependencies:
# - tesseract-ocr and multilingual language packs (eng, tel, hin, tam, kan, mal, ben, guj, pan, ori)
# - libgl1, libglib2.0-0, libgomp1 for OpenCV headless image processing
# - libzbar0 for local barcode and QR code decoding
# - libpq5 for PostgreSQL database client
# - curl for Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-tel \
    tesseract-ocr-hin \
    tesseract-ocr-tam \
    tesseract-ocr-kan \
    tesseract-ocr-mal \
    tesseract-ocr-ben \
    tesseract-ocr-guj \
    tesseract-ocr-pan \
    tesseract-ocr-ori \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libzbar0 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy pre-compiled Python wheels and built React SPA bundle
COPY --from=builder /install /usr/local

# Create dedicated non-root application user
RUN groupadd -g 10001 docuforge && \
    useradd -u 10001 -g docuforge -s /bin/bash -m docuforge

# Copy application source code and compiled frontend bundle
COPY . /app
COPY --from=frontend-builder /frontend/dist /app/dist

# Create and grant permissions for runtime storage directories
RUN mkdir -p \
    /app/data/uploads \
    /app/models/.paddleocr \
    && chmod +x /app/entrypoint.sh \
    && chown -R docuforge:docuforge /app

USER docuforge

EXPOSE 8000

# Container Liveness & Readiness Healthcheck
HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'curl -f http://localhost:${PORT:-8000}/health || exit 1'

ENTRYPOINT ["/app/entrypoint.sh"]

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-4}"]
