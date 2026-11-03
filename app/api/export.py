"""
DocuForge AI - Universal Document Export Endpoints
"""

import shutil
import tempfile
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Response, status

from app.core.pipeline import DocuForgePipeline
from app.core.exporter import UniversalDocumentExporter

router = APIRouter(prefix="/v1", tags=["Universal Exporters"])
pipeline_instance = DocuForgePipeline()


@router.post("/export")
async def export_document(
    file: UploadFile = File(...),
    format: str = Query("markdown", description="markdown | tally_xml | json")
):
    """Parses document and returns exported representation (Markdown, Tally XML, or JSON)."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        res = pipeline_instance.process(temp_path)

        fmt = format.lower().strip()
        if fmt == "markdown":
            return Response(
                content=res.universal_markdown,
                media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="{Path(file.filename).stem}.md"'}
            )
        elif fmt == "tally_xml":
            xml_content = UniversalDocumentExporter.to_tally_xml(res)
            return Response(
                content=xml_content,
                media_type="application/xml",
                headers={"Content-Disposition": f'attachment; filename="{Path(file.filename).stem}_tally.xml"'}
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
                detail=f"Unsupported export format '{format}'. Use 'markdown', 'tally_xml', or 'json'."
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
