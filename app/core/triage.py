"""
DocuForge AI - Document Triage Subsystem
Analyzes document formats, vector layers, raster density, and structure to route processing optimally.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Union
import fitz  # PyMuPDF
from PIL import Image

from app.models.document import DocumentClassification, DocumentTriageResult

logger = logging.getLogger("DocuForge.Triage")


class DocumentTriageEngine:
    SUPPORTED_RASTER = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
    SUPPORTED_DOCUMENTS = {".pdf", ".docx", ".doc"}

    def analyze(self, file_path: Union[str, Path]) -> DocumentTriageResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Target document not found at: {path}")

        suffix = path.suffix.lower()
        if suffix in self.SUPPORTED_RASTER:
            return self._triage_image(path)
        elif suffix == ".pdf":
            return self._triage_pdf(path)
        elif suffix in {".docx", ".doc"}:
            return self._triage_docx(path)
        else:
            raise ValueError(f"Unsupported file format: '{suffix}'")

    def _triage_pdf(self, path: Path) -> DocumentTriageResult:
        total_characters = 0
        total_images = 0
        total_image_area_ratio = 0.0
        pages_with_vector_text = 0
        pages_with_vector_tables = 0

        with fitz.open(str(path)) as doc:
            page_count = len(doc)
            for page in doc:
                # 1. Text Layer Analysis
                text = page.get_text("text").strip()
                char_count = len(text)
                total_characters += char_count
                if char_count > 60:
                    pages_with_vector_text += 1

                # 2. Raster Image Coverage
                image_list = page.get_images(full=True)
                total_images += len(image_list)

                page_rect = page.rect
                page_area = max(1.0, page_rect.width * page_rect.height)
                accumulated_img_area = 0.0

                for img_info in image_list:
                    xref = img_info[0]
                    try:
                        rects = page.get_image_rects(xref)
                        for r in rects:
                            accumulated_img_area += (r.width * r.height)
                    except Exception as ex:
                        logger.debug(f"Could not compute rect for image xref {xref}: {ex}")

                total_image_area_ratio += (accumulated_img_area / page_area)

                # 3. Vector Table Lines
                drawings = page.get_drawings()
                h_lines = 0
                v_lines = 0
                for item in drawings:
                    for sub in item.get("items", []):
                        if sub[0] == "l":  # Line
                            p1, p2 = sub[1], sub[2]
                            if abs(p1.y - p2.y) < 2.0 and abs(p1.x - p2.x) > 25.0:
                                h_lines += 1
                            elif abs(p1.x - p2.x) < 2.0 and abs(p1.y - p2.y) > 25.0:
                                v_lines += 1

                if h_lines >= 4 and v_lines >= 2:
                    pages_with_vector_tables += 1

        avg_char_density = total_characters / max(1, page_count)
        avg_img_ratio = min(1.0, total_image_area_ratio / max(1, page_count))
        text_page_ratio = pages_with_vector_text / max(1, page_count)
        table_page_ratio = pages_with_vector_tables / max(1, page_count)

        # Classification Heuristics
        has_text_layer = text_page_ratio >= 0.70 and avg_char_density > 150
        has_raster = total_images > 0
        has_vector_lines = table_page_ratio >= 0.25

        if has_text_layer and avg_img_ratio < 0.20:
            doc_type = DocumentClassification.DIGITAL_PDF
            needs_ocr = False
            confidence = 0.96
        elif has_text_layer and avg_img_ratio >= 0.20:
            doc_type = DocumentClassification.IMAGE_PDF
            needs_ocr = True  # OCR required for raster embedded elements
            confidence = 0.88
        elif table_page_ratio >= 0.40 and not has_text_layer:
            doc_type = DocumentClassification.TABLE_PDF
            needs_ocr = True
            confidence = 0.92
        else:
            doc_type = DocumentClassification.SCANNED_PDF
            needs_ocr = True
            confidence = 0.94

        return DocumentTriageResult(
            doc_type=doc_type,
            page_count=page_count,
            has_text_layer=has_text_layer,
            has_raster_images=has_raster,
            has_vector_lines=has_vector_lines,
            image_coverage_ratio=round(avg_img_ratio, 4),
            character_density=round(avg_char_density, 2),
            needs_ocr=needs_ocr,
            needs_preprocessing=needs_ocr,
            needs_table_extraction=(table_page_ratio > 0.15),
            confidence=confidence,
            metadata={
                "total_images": total_images,
                "text_page_ratio": round(text_page_ratio, 2),
                "table_page_ratio": round(table_page_ratio, 2),
            }
        )

    def _triage_image(self, path: Path) -> DocumentTriageResult:
        with Image.open(path) as img:
            w, h = img.size
            format_name = img.format or "UNKNOWN"

        return DocumentTriageResult(
            doc_type=DocumentClassification.PURE_IMAGE,
            page_count=1,
            has_text_layer=False,
            has_raster_images=True,
            has_vector_lines=False,
            image_coverage_ratio=1.0,
            character_density=0.0,
            needs_ocr=True,
            needs_preprocessing=True,
            needs_table_extraction=True,
            confidence=0.99,
            metadata={"width": w, "height": h, "image_format": format_name}
        )

    def _triage_docx(self, path: Path) -> DocumentTriageResult:
        return DocumentTriageResult(
            doc_type=DocumentClassification.DOCX,
            page_count=1,
            has_text_layer=True,
            has_raster_images=False,
            has_vector_lines=False,
            image_coverage_ratio=0.0,
            character_density=500.0,
            needs_ocr=False,
            needs_preprocessing=False,
            needs_table_extraction=True,
            confidence=0.90,
            metadata={"file_size_bytes": path.stat().st_size}
        )

