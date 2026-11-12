# syntax=docker/dockerfile:1.4
# DocuForge Enterprise Telecom KYC Appliance - Standalone Production Container
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies for OpenCV and image operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy standalone appliance source code
COPY . /app/enterprise_kyc_extractor

# Create evidence and data directories
RUN mkdir -p /app/evidence_output /app/data/samples

EXPOSE 8005

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8005/api/v1/health || exit 1

CMD ["uvicorn", "enterprise_kyc_extractor.api:app", "--host", "0.0.0.0", "--port", "8005"]

