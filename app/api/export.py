"""
DocuForge AI - Universal Document Export Endpoints
Hardened for Step 8: Upload validation, secure temp files, and safe error handling.
"""

from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Response, status

from app.core.pipeline import DocuForgePipeline
from app.core.exporter import UniversalDocumentExporter
from app.core.security import validate_upload_file, secure_temp_file, sanitize_filename, safe_error_message

router = APIRouter(prefix="/v1", tags=["Universal Exporters"])
pipeline_instance = DocuForgePipeline()


@router.post("/export")
async def export_document(
    file: UploadFile = File(...),
    format: str = Query("markdown", description="markdown | tally_xml | json")
):
    """Parses document and returns exported representation (Markdown, Tally XML, or JSON)."""
    file_bytes = await file.read()
    clean_filename = sanitize_filename(file.filename)
    validate_upload_file(file_bytes, clean_filename, file.content_type)

    with secure_temp_file(file_bytes, clean_filename, prefix="docuforge_export_") as (temp_path, safe_name):
        try:
            res = pipeline_instance.process(temp_path)
            fmt = format.lower().strip()
            stem = Path(safe_name).stem
            if fmt == "markdown":
                return Response(
                    content=res.universal_markdown,
                    media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="{stem}.md"'}
                )
            elif fmt == "tally_xml":
                xml_content = UniversalDocumentExporter.to_tally_xml(res)
                return Response(
                    content=xml_content,
                    media_type="application/xml",
                    headers={"Content-Disposition": f'attachment; filename="{stem}_tally.xml"'}
                )
            elif fmt == "json":
                return {
                    "filename": res.filename,
                    "doc_type": res.doc_type,
                    "pages": res.page_count,
                    "quality_score": res.quality_score,
                    "universal_markdown": res.universal_markdown,
                    "entities": [e.__dict__ for e in res.entities],
                    "tables": [t.__dict__ for t in res.tables],
                }
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported export format '{format}'. Supported formats: markdown, tally_xml, json."
                )
        except HTTPException:
            raise
        except Exception as ex:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Export processing failed: {safe_error_message(ex)}"
            )
