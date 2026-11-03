"""
DocuForge AI - Entity & Information Extraction Endpoints
"""

import os
import shutil
import tempfile
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.core.pipeline import DocuForgePipeline
from app.api.ocr import _serialize_bbox
from app.schemas.responses import (
    ExtractedEntitySchema,
    KeyValueAssociationSchema,
    TableDataSchema,
)

router = APIRouter(prefix="/v1", tags=["Information Extraction"])
pipeline_instance = DocuForgePipeline()


@router.post("/extract")
async def extract_information(file: UploadFile = File(...)):
    """Extracts key business entities, key-value mappings, and tabular structures."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        res = pipeline_instance.process(temp_path)

        return {
            "success": True,
            "filename": file.filename,
            "quality_score": res.quality_score,
            "entities": [
                ExtractedEntitySchema(
                    entity_type=e.entity_type,
                    value=e.value,
                    normalized=e.normalized,
                    confidence=e.confidence,
                    source_text=e.source_text,
                    page=e.page,
                    bbox=_serialize_bbox(e.bbox),
                    validation_status=e.validation_status,
                    validation_error=e.validation_error
                )
                for e in res.entities
            ],
            "key_values": [
                KeyValueAssociationSchema(
                    label_text=kv.label_text,
                    value_text=kv.value_text,
                    label_bbox=_serialize_bbox(kv.label_bbox),
                    value_bbox=_serialize_bbox(kv.value_bbox),
                    page=kv.page,
                    confidence=kv.confidence,
                    geometric_relation=kv.geometric_relation
                )
                for kv in res.key_values
            ],
            "tables": [
                TableDataSchema(
                    page=t.page,
                    table_index=t.table_index,
                    bbox=_serialize_bbox(t.bbox),
                    rows=t.rows,
                    cols=t.cols,
                    headers=t.headers,
                    data=t.data,
                    confidence=t.confidence,
                    extraction_method=t.extraction_method,
                    markdown=t.to_markdown()
                )
                for t in res.tables
            ]
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
