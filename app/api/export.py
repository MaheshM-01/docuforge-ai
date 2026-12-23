"""
DocuForge AI - Universal Document Export Endpoints
"""

import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Response, status

from app.api.ocr import serialize_entities, serialize_key_values, serialize_tables
from app.core.exporter import UniversalDocumentExporter
from app.core.upload_guard import get_pipeline, run_document_task, save_validated_upload

router = APIRouter(prefix="/v1", tags=["Universal Exporters"])


@router.post("/export")
async def export_document(
    file: UploadFile = File(...),
    format: str = Query("markdown", description="markdown | tally_xml | json")
):
    """Parses document and returns exported representation (Markdown, Tally XML, or JSON)."""
    fmt = format.lower().strip()
    if fmt not in {"markdown", "tally_xml", "json"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported export format '{format}'. Choose markdown, tally_xml, or json.",
        )

    temp_dir, temp_path, safe_filename = await save_validated_upload(file)

    try:
        res = await run_document_task(get_pipeline().process, temp_path)

        if fmt == "markdown":
            return Response(
                content=res.universal_markdown,
                media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="{Path(safe_filename).stem}.md"'},
            )
        if fmt == "tally_xml":
            xml_content = await run_document_task(UniversalDocumentExporter.to_tally_xml, res)
            return Response(
                content=xml_content,
                media_type="application/xml",
                headers={"Content-Disposition": f'attachment; filename="{Path(safe_filename).stem}_tally.xml"'},
            )
        return {
            "success": True,
            "filename": safe_filename,
            "doc_type": res.doc_type,
            "page_count": res.page_count,
            "quality_score": res.quality_score,
            "universal_markdown": res.universal_markdown,
            "entities": [e.model_dump() for e in serialize_entities(res.entities)],
            "key_values": [kv.model_dump() for kv in serialize_key_values(res.key_values)],
            "tables": [t.model_dump() for t in serialize_tables(res.tables)],
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
