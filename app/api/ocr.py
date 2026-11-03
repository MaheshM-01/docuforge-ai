"""
DocuForge AI - OCR & Document Intelligence Endpoints
"""

import os
import shutil
import tempfile
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.config import settings
from app.core.pipeline import DocuForgePipeline
from app.schemas.responses import (
    PipelineResponseSchema,
    BoundingBoxSchema,
    OCRLineSchema,
    PageResultSchema,
    TableDataSchema,
    ExtractedEntitySchema,
    KeyValueAssociationSchema,
    DocumentTriageSchema,
)

router = APIRouter(prefix="/v1", tags=["OCR & Intelligence"])
pipeline_instance = DocuForgePipeline()


def _serialize_bbox(bbox) -> BoundingBoxSchema:
    return BoundingBoxSchema(
        x1=round(bbox.x1, 2),
        y1=round(bbox.y1, 2),
        x2=round(bbox.x2, 2),
        y2=round(bbox.y2, 2),
        width=round(bbox.width, 2),
        height=round(bbox.height, 2),
    )


@router.post("/ocr", response_model=PipelineResponseSchema)
async def process_document_ocr(file: UploadFile = File(...)):
    """
    Primary Document Intelligence Endpoint.
    Ingests PDF or raster images, performs triage, OpenCV conditioning,
    OCR/vector extraction, 2D layout reading-order sorting, NLP entity extraction,
    table detection, and universal Markdown generation.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    allowed_exts = {".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp", ".webp"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported format '{file_ext}'. Allowed: {', '.join(allowed_exts)}"
        )

    # Save to safe tempfile
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Execute Pipeline
        res = pipeline_instance.process(temp_path)

        # Map to Pydantic Response Schema
        pages_schema = []
        for p in res.pages:
            lines_schema = [
                OCRLineSchema(
                    text=l.text,
                    confidence=l.confidence,
                    bbox=_serialize_bbox(l.bbox),
                    polygon=l.polygon,
                    page=l.page,
                    line_index=l.line_index,
                    origin=l.origin,
                    reading_order_idx=l.reading_order_idx
                )
                for l in p.lines
            ]
            pages_schema.append(
                PageResultSchema(
                    page_number=p.page_number,
                    width=round(p.width, 2),
                    height=round(p.height, 2),
                    line_count=p.line_count,
                    avg_confidence=p.avg_confidence,
                    lines=lines_schema,
                    full_text=p.full_text,
                    reading_order_text=p.reading_order_text
                )
            )

        entities_schema = [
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
        ]

        tables_schema = [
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

        kvs_schema = [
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
        ]

        triage_schema = DocumentTriageSchema(
            doc_type=res.triage.doc_type.value,
            page_count=res.triage.page_count,
            has_text_layer=res.triage.has_text_layer,
            has_raster_images=res.triage.has_raster_images,
            has_vector_lines=res.triage.has_vector_lines,
            character_density=res.triage.character_density,
            needs_ocr=res.triage.needs_ocr,
            confidence=res.triage.confidence
        )

        return PipelineResponseSchema(
            success=True,
            filename=file.filename,
            doc_type=res.doc_type,
            page_count=res.page_count,
            quality_score=res.quality_score,
            processing_time_ms=res.processing_time_ms,
            confidence_distribution=res.confidence_distribution,
            triage=triage_schema,
            pages=pages_schema,
            entities=entities_schema,
            tables=tables_schema,
            key_values=kvs_schema,
            universal_markdown=res.universal_markdown,
            pipeline_steps=res.pipeline_steps,
            warnings=res.warnings
        )

    finally:
        # Guarantee cleanup of temporary disk storage
        if temp_path.exists():
            try:
                os.remove(temp_path)
            except Exception:
                pass
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass
