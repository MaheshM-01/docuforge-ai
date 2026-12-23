# ==============================================================================
# DocuForge AI — Production Dockerfile
# ==============================================================================
FROM python:3.11-slim

# System dependencies for OpenCV, PyMuPDF, and OCR rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt /app/
RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy source architecture
COPY . /app/

# Create runtime directories
RUN mkdir -p data/uploads data/samples evidence_output

EXPOSE 8000 8080

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
