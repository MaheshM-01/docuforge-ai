"""
DocuForge AI - Document Classification & Triage Endpoint
Hardened for Step 8: Upload validation, secure temp files, and safe error handling.
"""

from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.core.triage import DocumentTriageEngine
from app.core.security import validate_upload_file, secure_temp_file, sanitize_filename, safe_error_message
from app.schemas.responses import DocumentTriageSchema

router = APIRouter(prefix="/v1", tags=["Document Classification"])
triage_engine = DocumentTriageEngine()


@router.post("/classify", response_model=DocumentTriageSchema)
async def classify_document(file: UploadFile = File(...)):
    """Classifies incoming document format, character density, and whether OCR is required."""
    file_bytes = await file.read()
    clean_filename = sanitize_filename(file.filename)
    validate_upload_file(file_bytes, clean_filename, file.content_type)

    with secure_temp_file(file_bytes, clean_filename, prefix="docuforge_classify_") as (temp_path, safe_name):
        try:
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
        except Exception as ex:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Classification processing failed: {safe_error_message(ex)}"
            )
