"""
DocuForge AI — OCR Engine.
PaddleOCR v3 wrapper for document text extraction with bounding boxes and confidence scores.
"""

from paddleocr import PaddleOCR
from PIL import Image
import os
import logging

logger = logging.getLogger(__name__)


class OCREngine:
    """PaddleOCR v3 based OCR engine with multilingual support."""

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None

    def _get_ocr(self, lang: str = None) -> PaddleOCR:
        """Lazy-initialize PaddleOCR instance."""
        target_lang = lang or self.lang
        if self._ocr is None or target_lang != self.lang:
            self.lang = target_lang
            self._ocr = PaddleOCR(
                use_angle_cls=True,
                lang=self.lang,
                use_gpu=self.use_gpu,
                show_log=False,
            )
            logger.info(f"PaddleOCR initialized with lang={self.lang}")
        return self._ocr

    def process(self, file_path: str, lang: str = None) -> dict:
        """
        Process a document through OCR.

        Args:
            file_path: Path to PDF or image file.
            lang: Language code (en, ta, hi, te, etc.)

        Returns:
            OCRResponse dict with pages containing lines with text, bbox, confidence.
        """
        ocr = self._get_ocr(lang)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Run OCR
        results = ocr.ocr(file_path, cls=True)

        pages = []
        for page_idx, page_result in enumerate(results):
            lines = []
            if page_result:
                for line in page_result:
                    bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                    text = line[1][0]
                    confidence = round(float(line[1][1]), 4)

                    lines.append({
                        "text": text,
                        "confidence": confidence,
                        "bbox": {
                            "x1": bbox[0][0],
                            "y1": bbox[0][1],
                            "x2": bbox[2][0],
                            "y2": bbox[2][1],
                        },
                        "polygon": [
                            [coord[0], coord[1]] for coord in bbox
                        ],
                    })

            pages.append({
                "page_number": page_idx + 1,
                "line_count": len(lines),
                "lines": lines,
            })

        # Compute aggregate stats
        all_confidences = [
            line["confidence"]
            for page in pages
            for line in page["lines"]
        ]
        avg_confidence = (
            round(sum(all_confidences) / len(all_confidences), 4)
            if all_confidences else 0.0
        )
        full_text = "\n".join(
            line["text"]
            for page in pages
            for line in page["lines"]
        )

        return {
            "filename": os.path.basename(file_path),
            "page_count": len(pages),
            "total_lines": sum(p["line_count"] for p in pages),
            "average_confidence": avg_confidence,
            "full_text": full_text,
            "pages": pages,
        }
