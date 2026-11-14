# syntax=docker/dockerfile:1.4
# =========================================================================
# DocuForge Enterprise Telecom KYC Appliance - Standalone Containerfile
# =========================================================================
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies for OCR, OpenCV and Barcode
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-tel \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libzbar0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy appliance source code
COPY . /app/enterprise_kyc_extractor

RUN mkdir -p /app/enterprise_kyc_extractor/output/evidence \
             /app/enterprise_kyc_extractor/output/json \
             /app/enterprise_kyc_extractor/uploads

EXPOSE 8005

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8005/api/v1/health || exit 1

CMD ["uvicorn", "enterprise_kyc_extractor.api:app", "--host", "0.0.0.0", "--port", "8005"]
