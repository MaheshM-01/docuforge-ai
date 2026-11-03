"""
DocuForge AI - Document Classification & Triage Endpoint
"""

import os
import shutil
import tempfile
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.core.triage import DocumentTriageEngine
from app.schemas.responses import DocumentTriageSchema

router = APIRouter(prefix="/v1", tags=["Document Classification"])
triage_engine = DocumentTriageEngine()


@router.post("/classify", response_model=DocumentTriageSchema)
async def classify_document(file: UploadFile = File(...)):
    """Classifies incoming document format, character density, and whether OCR is required."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        res = triage_engine.analyze(temp_path)

        return DocumentTriageSchema(
            doc_type=res.doc_type.value,
            page_count=res.page_count,
            has_text_layer=res.has_text_layer,
            has_raster_images=res.has_raster_images,
            has_vector_lines=res.has_vector_lines,
            character_density=res.character_density,
            needs_ocr=res.needs_ocr,
            confidence=res.confidence
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
