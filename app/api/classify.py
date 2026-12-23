"""
DocuForge AI - Document Classification & Triage Endpoint
"""

import shutil
from fastapi import APIRouter, UploadFile, File

from app.core.triage import DocumentTriageEngine
from app.core.upload_guard import run_document_task, save_validated_upload
from app.schemas.responses import DocumentTriageSchema

router = APIRouter(prefix="/v1", tags=["Document Classification"])
triage_engine = DocumentTriageEngine()


@router.post("/classify", response_model=DocumentTriageSchema)
async def classify_document(file: UploadFile = File(...)):
    """Classifies incoming document format, character density, and whether OCR is required."""
    temp_dir, temp_path, _ = await save_validated_upload(file)

    try:
        res = await run_document_task(triage_engine.analyze, temp_path)

        return DocumentTriageSchema(
            doc_type=res.doc_type.value,
            page_count=res.page_count,
            has_text_layer=res.has_text_layer,
            has_raster_images=res.has_raster_images,
            has_vector_lines=res.has_vector_lines,
            character_density=res.character_density,
            needs_ocr=res.needs_ocr,
            confidence=res.confidence,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
