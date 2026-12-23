"""
DocuForge AI - PyMuPDF Vector & Raster Intelligence Subsystem
Extracts native text, coordinates, embedded graphics, and renders pages for OCR processing.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import fitz  # PyMuPDF
from PIL import Image
import numpy as np

from app.models.document import BoundingBox, OCRLine

logger = logging = __import__("logging").getLogger("DocuForge.PDFEngine")


class PDFIntelligenceEngine:
    def __init__(self, dpi: int = 300):
        self.dpi = dpi

    def extract_vector_text(self, pdf_path: str, page_num: int) -> List[OCRLine]:
        with fitz.open(pdf_path) as doc:
            if page_num < 1 or page_num > len(doc):
                raise IndexError(f"Page {page_num} out of bounds (total: {len(doc)})")
            page = doc[page_num - 1]
            text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

        extracted_lines: List[OCRLine] = []
        line_idx = 0

        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:  # Text block
                for line in block.get("lines", []):
                    line_spans = line.get("spans", [])
                    if not line_spans:
                        continue

                    full_line_text = "".join(span.get("text", "") for span in line_spans).strip()
                    if not full_line_text:
                        continue

                    bx1 = min(s["bbox"][0] for s in line_spans)
                    by1 = min(s["bbox"][1] for s in line_spans)
                    bx2 = max(s["bbox"][2] for s in line_spans)
                    by2 = max(s["bbox"][3] for s in line_spans)

                    bbox = BoundingBox(x1=bx1, y1=by1, x2=bx2, y2=by2)
                    poly = [
                        [bx1, by1],
                        [bx2, by1],
                        [bx2, by2],
                        [bx1, by2]
                    ]

                    extracted_lines.append(
                        OCRLine(
                            text=full_line_text,
                            confidence=0.99,  # Native vector text is 99% confident
                            bbox=bbox,
                            polygon=poly,
                            page=page_num,
                            line_index=line_idx,
                            origin="vector_text"
                        )
                    )
                    line_idx += 1

        return extracted_lines

    def render_page_to_numpy(self, pdf_path: str, page_num: int) -> np.ndarray:
        with fitz.open(pdf_path) as doc:
            if page_num < 1 or page_num > len(doc):
                raise IndexError(f"Page {page_num} out of bounds for rendering (total: {len(doc)})")
            page = doc[page_num - 1]
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, 3)).copy()

        # Convert RGB to BGR for OpenCV compatibility
        return img_np[:, :, ::-1].copy()

    def crop_bounding_box(
        self,
        pdf_path: str,
        page_num: int,
        bbox: BoundingBox,
        padding: int = 8
    ) -> Image.Image:
        with fitz.open(pdf_path) as doc:
            if page_num < 1 or page_num > len(doc):
                raise IndexError(f"Page {page_num} out of bounds for crop")
            page = doc[page_num - 1]
            rect = fitz.Rect(
                max(0, bbox.x1 - padding),
                max(0, bbox.y1 - padding),
                min(page.rect.width, bbox.x2 + padding),
                min(page.rect.height, bbox.y2 + padding)
            )
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    def get_page_dimensions(self, pdf_path: str, page_num: int) -> Tuple[float, float]:
        with fitz.open(pdf_path) as doc:
            if page_num < 1 or page_num > len(doc):
                raise IndexError(f"Page {page_num} out of bounds")
            page = doc[page_num - 1]
            return float(page.rect.width), float(page.rect.height)

