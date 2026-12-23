"""
Universal AI Document Intelligence Platform — PDF Intelligence & Page Splitting Engine
Leverages PyMuPDF (fitz) for PDF validation, high-DPI rasterization, vector text triage, and page demuxing.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import pymupdf as fitz
from PIL import Image

from configs.logging_config import logger


class PDFProcessor:
    def __init__(self, target_dpi: int = 300, thumbnail_dpi: int = 72):
        self.target_dpi = target_dpi
        self.thumbnail_dpi = thumbnail_dpi

    @staticmethod
    def validate_pdf(pdf_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validates PDF integrity and structure.
        Detects corrupt files, password encryption, and zero-page shells.
        """
        if not pdf_path.exists():
            return False, "File does not exist"
        if pdf_path.stat().st_size == 0:
            return False, "Zero-byte empty file"

        try:
            with fitz.open(str(pdf_path)) as doc:
                if doc.is_encrypted:
                    return False, "Password-encrypted PDF is not supported"
                if doc.page_count == 0:
                    return False, "PDF contains zero pages"
                # Probe first page rendering to confirm no corrupt stream objects
                _ = doc[0].rect
            return True, None
        except Exception as e:
            logger.warning(f"PDF validation failed for {pdf_path.name}: {e}")
            return False, f"Corrupted or invalid PDF structure: {str(e)}"

    @staticmethod
    def extract_pdf_metadata(pdf_path: Path) -> Dict[str, Any]:
        """Extracts document-level metadata and vector layer metrics."""
        with fitz.open(str(pdf_path)) as doc:
            meta = doc.metadata or {}
            page_count = doc.page_count
            total_chars = 0
            has_vector = False

            for page in doc:
                text = page.get_text()
                total_chars += len(text.strip())
                if len(text.strip()) > 30:
                    has_vector = True

            return {
                "page_count": page_count,
                "title": meta.get("title") or None,
                "author": meta.get("author") or None,
                "creator": meta.get("creator") or None,
                "producer": meta.get("producer") or None,
                "creation_date": meta.get("creationDate") or None,
                "has_vector_text": has_vector,
                "total_vector_characters": total_chars
            }

    def split_and_render_pages(
        self,
        pdf_path: Path,
        output_dir: Path
    ) -> List[Dict[str, Any]]:
        """
        Extracts and rasterizes all pages from a multi-page PDF document.
        Saves high-DPI page images for extraction and low-DPI thumbnails for UI viewer.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        pages_result: List[Dict[str, Any]] = []

        with fitz.open(str(pdf_path)) as doc:
            for p_idx, page in enumerate(doc):
                page_no = p_idx + 1

                # 1. Render High-Resolution Extraction Image (300 DPI)
                pix = page.get_pixmap(dpi=self.target_dpi)
                page_img_path = output_dir / f"page_{page_no}.png"
                pix.save(str(page_img_path))

                # 2. Render UI Viewer Thumbnail (72 DPI)
                thumb_pix = page.get_pixmap(dpi=self.thumbnail_dpi)
                thumb_path = output_dir / f"thumb_page_{page_no}.png"
                thumb_pix.save(str(thumb_path))

                # 3. Vector text layer inspection
                page_text = page.get_text()
                char_count = len(page_text.strip())
                has_vector = char_count > 30

                pages_result.append({
                    "page_number": page_no,
                    "image_path": page_img_path,
                    "thumbnail_path": thumb_path,
                    "has_vector_text": has_vector,
                    "char_count": char_count,
                    "width": pix.width,
                    "height": pix.height
                })

        logger.info(f"Split & rendered {len(pages_result)} pages from {pdf_path.name} into {output_dir}")
        return pages_result
