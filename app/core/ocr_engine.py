"""
DocuForge AI - Modular OCR Subsystem
Provides a thread-safe BaseOCREngine interface with RapidOCR ONNX primary runtime,
optional PaddleOCR/Tesseract backends driven by settings.OCR_ENGINE_TYPE, and clean fallback.
"""

from abc import ABC, abstractmethod
import logging
import os
from pathlib import Path
import threading
from typing import Any, List, Optional, Sequence
import numpy as np

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from app.config import settings
from app.models.document import BoundingBox, OCRLine

logger = logging.getLogger("DocuForge.OCR")


class BaseOCREngine(ABC):
    @abstractmethod
    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        """Perform text detection and recognition on an input image array."""
        pass


def _build_ocr_line(
    polygon: Sequence[Sequence[float]],
    text: str,
    confidence: float,
    page_num: int,
    line_index: int,
) -> Optional[OCRLine]:
    clean = str(text).strip()
    if not clean:
        return None
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return OCRLine(
        text=clean,
        confidence=round(float(confidence), 4),
        bbox=BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
        polygon=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in polygon],
        page=page_num,
        line_index=line_index,
        origin="ocr",
    )


class RapidOCREngine(BaseOCREngine):
    _instance: Optional["RapidOCREngine"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._model: Optional[Any] = None
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "RapidOCREngine":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info("Lazy initializing RapidOCR ONNX engine")
                    from rapidocr_onnxruntime import RapidOCR
                    self._model = RapidOCR()
        return self._model

    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        if image is None or image.size == 0:
            return []
        model = self._get_model()
        rapid_res, _ = model(image)
        extracted: List[OCRLine] = []
        for idx, item in enumerate(rapid_res or []):
            line = _build_ocr_line(item[0], item[1], item[2], page_num, idx)
            if line is not None:
                extracted.append(line)
        return extracted


class PaddleOCREngine(BaseOCREngine):
    _instance: Optional["PaddleOCREngine"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        lang: str = settings.OCR_LANG,
        use_gpu: bool = settings.OCR_USE_GPU,
        use_angle_cls: bool = settings.OCR_USE_ANGLE_CLS,
    ):
        self.lang = lang
        self.use_gpu = use_gpu
        self.use_angle_cls = use_angle_cls
        self._model: Optional[Any] = None
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "PaddleOCREngine":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @staticmethod
    def _ensure_cache_dirs() -> None:
        local_models_dir: Path = settings.BASE_DIR / "models" / ".paddleocr"
        local_models_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLEOCR_HOME", str(local_models_dir))
        os.environ.setdefault("PADDLE_HOME", str(local_models_dir))

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(f"Lazy initializing PaddleOCR (lang={self.lang}, gpu={self.use_gpu})")
                    self._ensure_cache_dirs()
                    try:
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
                    except (ImportError, ValueError, OSError, RuntimeError) as exc:
                        logger.warning("PaddleOCR unavailable (%s); falling back cleanly to RapidOCR.", exc)
                        self._model = RapidOCREngine.get_instance()
        return self._model

    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        if image is None or image.size == 0:
            return []

        model = self._get_model()
        if isinstance(model, RapidOCREngine):
            return model.recognize(image, page_num=page_num)

        results = model.ocr(image, cls=self.use_angle_cls)
        if not results or not results[0]:
            return []

        extracted_lines: List[OCRLine] = []
        for idx, line_data in enumerate(results[0]):
            line = _build_ocr_line(line_data[0], line_data[1][0], line_data[1][1], page_num, idx)
            if line is not None:
                extracted_lines.append(line)
        return extracted_lines


class TesseractOCREngine(BaseOCREngine):
    _instance: Optional["TesseractOCREngine"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "TesseractOCREngine":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def recognize(self, image: np.ndarray, page_num: int = 1) -> List[OCRLine]:
        if image is None or image.size == 0:
            return []
        try:
            import pytesseract
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        except Exception as exc:
            logger.warning("Tesseract unavailable (%s); falling back to RapidOCR.", exc)
            return RapidOCREngine.get_instance().recognize(image, page_num=page_num)

        extracted: List[OCRLine] = []
        n = len(data.get("text", []))
        for idx in range(n):
            txt = (data["text"][idx] or "").strip()
            if not txt:
                continue
            x, y, w, h = data["left"][idx], data["top"][idx], data["width"][idx], data["height"][idx]
            conf_raw = float(data["conf"][idx]) if str(data["conf"][idx]) not in {"-1", ""} else 0.0
            conf = max(0.0, min(1.0, conf_raw / 100.0))
            poly = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            line = _build_ocr_line(poly, txt, conf, page_num, len(extracted))
            if line is not None:
                extracted.append(line)
        return extracted


def get_ocr_engine() -> BaseOCREngine:
    """Factory function honoring settings.OCR_ENGINE_TYPE cleanly."""
    engine_type = (settings.OCR_ENGINE_TYPE or "rapidocr").strip().lower()
    if engine_type == "paddleocr":
        return PaddleOCREngine.get_instance()
    if engine_type in {"tesseract", "tesseract_cpp"}:
        return TesseractOCREngine.get_instance()
    return RapidOCREngine.get_instance()
