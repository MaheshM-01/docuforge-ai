"""
DocuForge AI — OCR API endpoint.
Week 1 deliverable: Upload PDF/image → get OCR results with text + bbox + confidence.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Optional
import tempfile
import os

from app.core.ocr_engine import OCREngine
from app.schemas.responses import OCRResponse

router = APIRouter()
ocr_engine = OCREngine()


@router.post("/ocr", response_model=OCRResponse)
async def process_ocr(
    file: UploadFile = File(...),
    lang: Optional[str] = "en",
):
    """
    Process a document through OCR pipeline.
    
    - Accepts PDF, JPG, PNG files
    - Returns text + bounding boxes + confidence scores per line
    - Supports multilingual (en, ta, hi, te)
    """
    # Validate file type
    allowed_types = [
        "application/pdf",
        "image/jpeg",
        "image/png",
        "image/tiff",
    ]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Allowed: {allowed_types}",
        )

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Run OCR
        result = ocr_engine.process(tmp_path, lang=lang)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
