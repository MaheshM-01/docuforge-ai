"""
DocuForge AI - OCR & Document Intelligence Endpoints
"""

import shutil
from typing import List
import cv2
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Response, status

from app.core.upload_guard import get_pipeline, run_document_task, save_validated_upload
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


def _serialize_bbox(bbox) -> BoundingBoxSchema:
    return BoundingBoxSchema(
        x1=round(bbox.x1, 2),
        y1=round(bbox.y1, 2),
        x2=round(bbox.x2, 2),
        y2=round(bbox.y2, 2),
        width=round(bbox.width, 2),
        height=round(bbox.height, 2),
    )


def serialize_entities(entities) -> List[ExtractedEntitySchema]:
    return [
        ExtractedEntitySchema(
            entity_type=e.entity_type,
            value=e.value,
            normalized=e.normalized,
            confidence=e.confidence,
            source_text=e.source_text,
            page=e.page,
            bbox=_serialize_bbox(e.bbox),
            validation_status=e.validation_status,
            validation_error=e.validation_error,
        )
        for e in entities
    ]


def serialize_tables(tables) -> List[TableDataSchema]:
    return [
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
            markdown=t.to_markdown(),
        )
        for t in tables
    ]


def serialize_key_values(key_values) -> List[KeyValueAssociationSchema]:
    return [
        KeyValueAssociationSchema(
            label_text=kv.label_text,
            value_text=kv.value_text,
            label_bbox=_serialize_bbox(kv.label_bbox),
            value_bbox=_serialize_bbox(kv.value_bbox),
            page=kv.page,
            confidence=kv.confidence,
            geometric_relation=kv.geometric_relation,
        )
        for kv in key_values
    ]


@router.post("/ocr", response_model=PipelineResponseSchema)
async def process_document_ocr(file: UploadFile = File(...)):
    """
    Primary Document Intelligence Endpoint.
    Ingests PDF or raster images, performs triage, OpenCV conditioning,
    OCR/vector extraction, 2D layout reading-order sorting, NLP entity extraction,
    table detection, and universal Markdown generation.
    """
    temp_dir, temp_path, safe_filename = await save_validated_upload(file)

    try:
        res = await run_document_task(get_pipeline().process, temp_path)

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
                    reading_order_idx=l.reading_order_idx,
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
                    reading_order_text=p.reading_order_text,
                )
            )

        triage_schema = DocumentTriageSchema(
            doc_type=res.triage.doc_type.value,
            page_count=res.triage.page_count,
            has_text_layer=res.triage.has_text_layer,
            has_raster_images=res.triage.has_raster_images,
            has_vector_lines=res.triage.has_vector_lines,
            character_density=res.triage.character_density,
            needs_ocr=res.triage.needs_ocr,
            confidence=res.triage.confidence,
        )

        return PipelineResponseSchema(
            success=True,
            filename=safe_filename,
            doc_type=res.doc_type,
            page_count=res.page_count,
            quality_score=res.quality_score,
            processing_time_ms=res.processing_time_ms,
            confidence_distribution=res.confidence_distribution,
            triage=triage_schema,
            pages=pages_schema,
            entities=serialize_entities(res.entities),
            tables=serialize_tables(res.tables),
            key_values=serialize_key_values(res.key_values),
            universal_markdown=res.universal_markdown,
            pipeline_steps=res.pipeline_steps,
            warnings=res.warnings,
        )

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/preview")
async def render_document_preview(
    file: UploadFile = File(...),
    page: int = Query(1, ge=1, le=50),
):
    """
    Renders a single page of an uploaded PDF or image as JPEG so the frontend
    Document Canvas displays real pages behind normalized OCR bounding boxes.
    """
    temp_dir, temp_path, _ = await save_validated_upload(file)
    try:
        if temp_path.suffix.lower() == ".pdf":
            img = await run_document_task(get_pipeline().pdf_engine.render_page_to_numpy, str(temp_path), page)
        else:
            if page != 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Raster images only contain page 1.",
                )
            img = await run_document_task(cv2.imread, str(temp_path))

        if img is None or img.size == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unable to render page preview")

        ok, buf = await run_document_task(cv2.imencode, ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="JPEG encoding failed")

        return Response(content=buf.tobytes(), media_type="image/jpeg")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
