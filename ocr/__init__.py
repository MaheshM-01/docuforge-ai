"""
Universal AI Document Intelligence Platform — OCR Subsystem
Provides domain models, born-digital PDF extraction, engine interfaces,
deterministic mock and neural adapters, orientation resolution, and coordinate back-mapping.
"""

from ocr.models import (
    ConfidenceStatus,
    ExtractionMethod,
    EngineStatus,
    ReadingOrder,
    OCRWord,
    OCRLine,
    OCRBlock,
    OrientationHypothesis,
    OrientationResolutionResult,
    OCRProcessingMetadata,
    OCRFailure,
    OCRAuditRecord,
    OCRCandidateResult,
    OCRPageResult,
    OCRRequest,
)
from ocr.engine_interface import BaseOCREngine
from ocr.digital_extractor import BornDigitalPDFExtractor, PointPixelConverter, DigitalExtractionAssessment
from ocr.mock_engine import MockOCREngine
from ocr.paddle_engine import PaddleOCREngine
from ocr.rapid_engine import RapidOCREngine
from ocr.orientation_resolver import OrientationResolver
from ocr.ocr_service import OCRService


def __getattr__(name: str):
    if name == "MasterExtractionService":
        from ocr.extraction_service import MasterExtractionService
        return MasterExtractionService
    if name == "LocalQwen2VLMEngine":
        from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine
        return LocalQwen2VLMEngine
    if name == "LocalCudaVLMEngine":
        from ocr.vlm_local_gpu import LocalCudaVLMEngine
        return LocalCudaVLMEngine
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = [
    "ConfidenceStatus",
    "ExtractionMethod",
    "EngineStatus",
    "ReadingOrder",
    "OCRWord",
    "OCRLine",
    "OCRBlock",
    "OrientationHypothesis",
    "OrientationResolutionResult",
    "OCRProcessingMetadata",
    "OCRFailure",
    "OCRAuditRecord",
    "OCRCandidateResult",
    "OCRPageResult",
    "OCRRequest",
    "BaseOCREngine",
    "BornDigitalPDFExtractor",
    "PointPixelConverter",
    "DigitalExtractionAssessment",
    "MockOCREngine",
    "PaddleOCREngine",
    "RapidOCREngine",
    "OrientationResolver",
    "OCRService",
    "MasterExtractionService",
    "LocalCudaVLMEngine",
    "LocalQwen2VLMEngine",
]
