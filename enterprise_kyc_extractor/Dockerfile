# =========================================================================
# DocuForge Enterprise Telecom KYC Appliance - Standalone Production Container
# Built for High-Throughput (30k docs/day), Zero-Cloud LLM On-Premise Execution
# =========================================================================
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app \
    PORT=8000 \
    APP_ENV=production

WORKDIR /app

# Install native system dependencies:
# - tesseract-ocr and multilingual Indian language packs
# - libgl1, libglib2.0-0, libgomp1 for OpenCV headless image processing
# - libzbar0 for local barcode and QR code decoding
# - libpq-dev / libpq5 for PostgreSQL client
# - curl for Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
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

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy appliance source code directly into package mount
COPY . /app/enterprise_kyc_extractor

# Ensure runtime output directories exist
RUN mkdir -p /app/enterprise_kyc_extractor/output/evidence \
             /app/enterprise_kyc_extractor/output/json \
             /app/enterprise_kyc_extractor/uploads

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "enterprise_kyc_extractor.api:app", "--host", "0.0.0.0", "--port", "8000"]
