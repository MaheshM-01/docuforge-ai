"""
DocuForge Enterprise Telecom KYC - Standalone Microservice API
FastAPI application for automated enterprise KYC ingestion, NLP analysis, and HITL manual review routing.
"""

import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from enterprise_kyc_extractor.models import AirtelCAFRecord
from enterprise_kyc_extractor.parser import AirtelCAFParser

BASE_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = Path("evidence_output")
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="DocuForge Telecom KYC Appliance API",
    version="1.0.0",
    description="Enterprise automated extraction, biometric cropping, NLP verification, and HITL manual review routing for Indian Telecom CAFs."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount evidence crops if directory exists
if EVIDENCE_DIR.exists():
    app.mount("/evidence", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")

# Mount static web UI if directory exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

parser_instance = AirtelCAFParser(evidence_dir=EVIDENCE_DIR)


@app.get("/", tags=["Console UI"])
def serve_ui():
    """Serves the interactive Enterprise Verification & Manual Review Console."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "DocuForge Telecom KYC Appliance API is running. Visit /docs for Swagger."}


@app.get("/api/v1/health", tags=["System Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "DocuForge Enterprise Telecom KYC Extractor",
        "supported_forms": ["Bharti Airtel Prepaid CAF", "Bharti Airtel Postpaid CAF"],
        "default_confidence_threshold": 0.85
    }


@app.post("/api/v1/extract-caf", response_model=AirtelCAFRecord, tags=["Telecom Extraction"])
def extract_airtel_caf(
    file: UploadFile = File(...),
    confidence_threshold: float = Query(0.85, ge=0.0, le=1.0, description="Minimum confidence threshold. Below this, items map to Manual Review.")
):
    """
    Ingests scanned Airtel CAF image and produces full structured extraction record.
    If accuracy or confidence falls below threshold, automatically constructs the HITL Manual Review Queue.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        record = parser_instance.parse(temp_path, confidence_threshold=confidence_threshold)
        return record
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"KYC Extraction failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
