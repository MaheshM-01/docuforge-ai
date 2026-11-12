"""
DocuForge AI - Modular OCR Subsystem
Provides an abstract base interface and production PaddleOCR implementation with lazy loading.
"""

import os
from abc import ABC, abstractmethod
import logging
from typing import List, Optional
import numpy as np

# Ensure protobuf compatibility and local models directory
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from app.config import settings
from app.models.document import BoundingBox, OCRLine

# Direct Paddle cache into local workspace models directory to avoid permissions issues
local_models_dir = settings.BASE_DIR / "models" / ".paddleocr"
local_models_dir.mkdir(parents=True, exist_ok=True)
os.environ["PADDLEOCR_HOME"] = str(local_models_dir)
os.environ["PADDLE_HOME"] = str(local_models_dir)

logger = logging.getLogger("DocuForge.OCR")


class BaseOCREngine(ABC):
    @abstractmethod
    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        """Perform text detection and recognition on an input image array."""
        pass


class PaddleOCREngine(BaseOCREngine):
    _instance: Optional["PaddleOCREngine"] = None
    _model: Optional[object] = None

    def __init__(
        self,
        lang: str = settings.OCR_LANG,
        use_gpu: bool = settings.OCR_USE_GPU,
        use_angle_cls: bool = settings.OCR_USE_ANGLE_CLS,
    ):
        self.lang = lang
        self.use_gpu = use_gpu
        self.use_angle_cls = use_angle_cls

    @classmethod
    def get_instance(cls) -> "PaddleOCREngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_model(self):
        if self._model is None:
            logger.info(f"Lazy initializing PaddleOCR (lang={self.lang}, gpu={self.use_gpu})")
            from paddleocr import PaddleOCR
            self._model = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=self.use_gpu,
                show_log=False,
                det_db_thresh=settings.OCR_DET_DB_THRESH,
                det_db_box_thresh=settings.OCR_DET_DB_BOX_THRESH,
                rec_batch_num=settings.OCR_REC_BATCH_NUM,
                max_text_length=settings.OCR_MAX_TEXT_LENGTH,
            )
        return self._model

    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        if image is None or image.size == 0:
            return []

        model = self._get_model()
        results = model.ocr(image, cls=self.use_angle_cls)

        extracted_lines: List[OCRLine] = []
        if not results or not results[0]:
            return extracted_lines

        for idx, line_data in enumerate(results[0]):
            polygon = line_data[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            text = line_data[1][0].strip()
            confidence = float(line_data[1][1])

            if not text:
                continue

            x_coords = [p[0] for p in polygon]
            y_coords = [p[1] for p in polygon]

            bbox = BoundingBox(
                x1=min(x_coords),
                y1=min(y_coords),
                x2=max(x_coords),
                y2=max(y_coords)
            )

            extracted_lines.append(
                OCRLine(
                    text=text,
                    confidence=round(confidence, 4),
                    bbox=bbox,
                    polygon=[[round(p[0], 2), round(p[1], 2)] for p in polygon],
                    page=page_num,
                    line_index=idx,
                    origin="ocr"
                )
            )

        return extracted_lines


def get_ocr_engine() -> BaseOCREngine:
    """Factory function for acquiring the configured OCR engine."""
    return PaddleOCREngine.get_instance()
