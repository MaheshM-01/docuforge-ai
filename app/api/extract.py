"""
DocuForge AI - Entity & Information Extraction Endpoints
"""

import shutil
from fastapi import APIRouter, UploadFile, File

from app.core.upload_guard import get_pipeline, run_document_task, save_validated_upload
from app.api.ocr import serialize_entities, serialize_key_values, serialize_tables

router = APIRouter(prefix="/v1", tags=["Information Extraction"])


@router.post("/extract")
async def extract_information(file: UploadFile = File(...)):
    """Extracts key business entities, key-value mappings, and tabular structures."""
    temp_dir, temp_path, safe_filename = await save_validated_upload(file)

    try:
        res = await run_document_task(get_pipeline().process, temp_path)

        return {
            "success": True,
            "filename": safe_filename,
            "quality_score": res.quality_score,
            "entities": serialize_entities(res.entities),
            "key_values": serialize_key_values(res.key_values),
            "tables": serialize_tables(res.tables),
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
