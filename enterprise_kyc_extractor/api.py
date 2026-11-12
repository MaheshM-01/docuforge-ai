"""
DocuForge Enterprise Telecom KYC - Standalone Microservice API
FastAPI application for automated enterprise KYC ingestion and cross-verification.
"""

import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from enterprise_kyc_extractor.models import AirtelCAFRecord
from enterprise_kyc_extractor.parser import AirtelCAFParser

app = FastAPI(
    title="DocuForge Telecom KYC Appliance API",
    version="1.0.0",
    description="Enterprise automated extraction, biometric cropping, and verification appliance for Indian Telecom CAFs."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

parser_instance = AirtelCAFParser(evidence_dir=Path("evidence_output"))


@app.get("/api/v1/health", tags=["System Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "DocuForge Enterprise Telecom KYC Extractor",
        "supported_forms": ["Bharti Airtel Prepaid CAF", "Bharti Airtel Postpaid CAF"]
    }


@app.post("/api/v1/extract-caf", response_model=AirtelCAFRecord, tags=["Telecom Extraction"])
def extract_airtel_caf(file: UploadFile = File(...)):
    """Ingests scanned Airtel CAF image and produces full structured extraction record."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        record = parser_instance.parse(temp_path)
        return record
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"KYC Extraction failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
