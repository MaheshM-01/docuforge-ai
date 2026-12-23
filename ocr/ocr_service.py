"""
Universal AI Document Intelligence Platform — Master OCR Core Service
Coordinates born-digital PDF extraction, engine selection (real or deterministic mock),
orientation adjudication, and zero-drift coordinate mapping to pristine original documents.
"""

import time
from pathlib import Path
from typing import Optional, Dict, Any
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from preprocessing.coordinate_mapper import CoordinateMapper
from ocr.models import (
    OCRPageResult,
    OCRWord,
    OCRLine,
    OCRBlock,
    OCRFailure,
    OCRAuditRecord,
    ConfidenceStatus,
    ExtractionMethod,
    EngineStatus,
    OCRProcessingMetadata,
    OrientationResolutionResult,
    OrientationHypothesis,
)
from ocr.engine_interface import BaseOCREngine
from ocr.digital_extractor import BornDigitalPDFExtractor
from ocr.mock_engine import MockOCREngine
from ocr.paddle_engine import PaddleOCREngine
from ocr.rapid_engine import RapidOCREngine
from ocr.orientation_resolver import OrientationResolver
from configs.logging_config import logger
from configs.settings import settings


class OCRService:
    """
    Production OCR orchestrator for Phase 5B.
    Inspects digital vector suitability, routes to available OCR engine,
    resolves orientation, and back-projects bounding boxes to pristine original space.
    """

    def __init__(
        self,
        primary_engine: Optional[BaseOCREngine] = None,
        enable_digital_fast_path: bool = True,
        ambiguity_margin: float = 0.15,
    ):
        self.enable_digital_fast_path = enable_digital_fast_path
        self.digital_extractor = BornDigitalPDFExtractor()
        self.orientation_resolver = OrientationResolver(ambiguity_margin=ambiguity_margin)

        # Select default OCR engine based on runtime availability
        if primary_engine is not None:
            self.primary_engine = primary_engine
        else:
            rapid = RapidOCREngine(
                use_gpu=settings.OCR_USE_GPU,
                device=settings.OCR_DEVICE,
                gpu_id=settings.OCR_GPU_ID,
                lang=settings.OCR_LANG,
            )
            paddle = PaddleOCREngine(use_gpu=settings.OCR_USE_GPU, lang=settings.OCR_LANG)

            configured = settings.PRIMARY_OCR_ENGINE.lower()
            if configured == "rapidocr" and rapid.is_available():
                self.primary_engine = rapid
                logger.info("OCRService: Initialized primary engine RapidOCR (ONNX Runtime)")
            elif configured == "paddleocr" and paddle.is_available():
                self.primary_engine = paddle
                logger.info("OCRService: Initialized primary engine PaddleOCR")
            elif rapid.is_available():
                self.primary_engine = rapid
                logger.info("OCRService: Primary engine RapidOCR active (fallback from %s)", configured)
            elif paddle.is_available():
                self.primary_engine = paddle
                logger.info("OCRService: Primary engine PaddleOCR active (fallback from %s)", configured)
            else:
                self.primary_engine = MockOCREngine()
                logger.warning("OCRService: Primary engine set to MockOCREngine (No neural OCR engine available; mock fallback engaged)")

    def process_page(
        self,
        preprocessed_page: PreprocessedDocumentPage,
        pdf_source_path: Optional[Path] = None,
        language: str = "en",
        force_mock: bool = False,
    ) -> OCRPageResult:
        """
        Execute OCR processing on a preprocessed document page.

        Args:
            preprocessed_page: PreprocessedDocumentPage from Phase 4.
            pdf_source_path: Optional original PDF path for native digital vector extraction.
            language: Primary language code.
            force_mock: If True, forces MockOCREngine regardless of configuration.

        Returns:
            OCRPageResult with processed and original bounding boxes, words, lines, and orientation.
        """
        start_time = time.perf_counter()
        page_num = preprocessed_page.page_number

        try:
            # -------------------------------------------------------------
            # 1. Tier 0: Born-Digital Vector Extraction Fast Path
            # -------------------------------------------------------------
            if self.enable_digital_fast_path and pdf_source_path and pdf_source_path.exists():
                logger.debug("Checking digital vector text path for page %d of %s", page_num, pdf_source_path.name)
                # Determine target sizes
                proc_img = cv2.imread(str(preprocessed_page.processed_image_path))
                if proc_img is not None:
                    target_size = (proc_img.shape[1], proc_img.shape[0])
                else:
                    target_size = (2480, 3508)

                digital_res, assessment = self.digital_extractor.extract_page(
                    pdf_path=pdf_source_path,
                    page_number=page_num,
                    target_size_px=target_size,
                )

                if not assessment.should_fallback_to_ocr and not assessment.is_empty_page:
                    # Native vector text is abundant and authoritative!
                    # Map all word and line bounding boxes back to pristine original image space
                    self._map_result_coordinates(digital_res, preprocessed_page)
                    logger.info(
                        "Extracted page %d via born-digital path (%d words, zero OCR latency)",
                        page_num, len(digital_res.words),
                    )
                    return digital_res
                else:
                    logger.debug(
                        "Digital extraction fell back to OCR for page %d: %s",
                        page_num, assessment.fallback_reason,
                    )

            # -------------------------------------------------------------
            # 2. Select OCR Engine (Real vs Mock)
            # -------------------------------------------------------------
            if force_mock:
                engine = MockOCREngine()
                engine_status = EngineStatus.MOCK_FALLBACK
                degraded_reason = "Mock explicitly forced by caller"
            else:
                engine = self.primary_engine
                if not engine.is_available():
                    logger.warning("Configured OCR engine is not available; falling back to MockOCREngine")
                    engine = MockOCREngine()
                    engine_status = EngineStatus.MOCK_FALLBACK
                    degraded_reason = "Configured neural OCR engine is not available; mock fallback engaged"
                elif getattr(engine, "is_mock", False) or "mock" in engine.engine_name.lower():
                    engine_status = EngineStatus.MOCK_FALLBACK
                    degraded_reason = "Mock engine configured as primary engine"
                else:
                    engine_status = EngineStatus.REAL_OCR
                    degraded_reason = None

            # -------------------------------------------------------------
            # 3. Read Preprocessed Image & Execute OCR
            # -------------------------------------------------------------
            proc_path = preprocessed_page.processed_image_path
            if not proc_path.exists():
                raise FileNotFoundError(f"Preprocessed image not found: {proc_path}")

            image_bgr = cv2.imread(str(proc_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError(f"Failed to decode preprocessed image from {proc_path}")

            ocr_result = engine.extract_text(
                image=image_bgr,
                page_number=page_num,
                language=language,
            )

            # -------------------------------------------------------------
            # 4. Map Bounding Boxes to Pristine Original Coordinates
            # -------------------------------------------------------------
            self._map_result_coordinates(ocr_result, preprocessed_page)

            # -------------------------------------------------------------
            # 5. Adjudicate Orientation (Resolving Phase 4 Ambiguity)
            # -------------------------------------------------------------
            # Get engine angle hint if supported
            engine_angle_hint = None
            try:
                engine_angle_hint = engine.detect_orientation(image_bgr)
            except Exception as e:
                logger.debug("Engine angle detection skipped: %s", e)

            orientation_decision = self.orientation_resolver.resolve(
                phase4_estimated_angle=preprocessed_page.estimated_orientation,
                phase4_confidence=preprocessed_page.orientation_confidence,
                phase4_requires_verification=preprocessed_page.orientation_requires_ocr_verification,
                ocr_angle_prediction=engine_angle_hint,
                extracted_words=ocr_result.words,
                raw_text=ocr_result.raw_text,
            )
            ocr_result.orientation = orientation_decision

            # -------------------------------------------------------------
            # 6. Audit Telemetry & Latency Accounting
            # -------------------------------------------------------------
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            ocr_result.metadata.latency_ms = round(total_latency_ms, 2)
            ocr_result.engine_status = engine_status
            ocr_result.metadata.engine_status = engine_status
            ocr_result.degraded_reason = degraded_reason
            ocr_result.metadata.degraded_reason = degraded_reason
            if ocr_result.audit:
                ocr_result.audit.latency_ms = round(total_latency_ms, 2)

            logger.info(
                "OCR complete for page %d: %d words, status=%s, orientation=%d° (conf=%.2f) in %.1f ms",
                page_num, len(ocr_result.words),
                engine_status.value,
                orientation_decision.resolved_angle,
                orientation_decision.confidence or 0.0,
                total_latency_ms,
            )
            return ocr_result

        except Exception as exc:
            # Graceful degradation without crashing batch pipeline
            total_latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error("OCR failure on page %d: %s", page_num, exc, exc_info=True)

            failure_record = OCRFailure(
                page_number=page_num,
                error_type=type(exc).__name__,
                message=str(exc),
                engine_attempted=self.primary_engine.engine_name if hasattr(self, "primary_engine") else "unknown",
            )

            return OCRPageResult(
                page_number=page_num,
                raw_text="",
                words=[],
                lines=[],
                blocks=[],
                mean_confidence=None,
                confidence_status=ConfidenceStatus.FALLBACK,
                engine_status=EngineStatus.OCR_UNAVAILABLE,
                degraded_reason=f"OCR execution failed: {str(exc)}",
                orientation=OrientationResolutionResult(
                    resolved_angle=preprocessed_page.estimated_orientation,
                    confidence=preprocessed_page.orientation_confidence,
                    confidence_status=ConfidenceStatus.ESTIMATED,
                    hypotheses=[OrientationHypothesis(
                        angle=preprocessed_page.estimated_orientation,
                        score=preprocessed_page.orientation_confidence,
                        reason="Fallback to Phase 4 estimate due to OCR failure",
                    )],
                    is_ambiguous=True,
                    verification_complete=False,
                    source="error_fallback",
                ),
                metadata=OCRProcessingMetadata(
                    engine_name="ErrorFallback",
                    extraction_method=ExtractionMethod.FALLBACK,
                    is_mock=True,
                    engine_status=EngineStatus.OCR_UNAVAILABLE,
                    degraded_reason=f"OCR execution failed: {str(exc)}",
                    latency_ms=round(total_latency_ms, 2),
                ),
                audit=OCRAuditRecord(
                    page_number=page_num,
                    engine_used="ErrorFallback",
                    extraction_method=ExtractionMethod.FALLBACK,
                    total_words=0,
                    total_lines=0,
                    latency_ms=round(total_latency_ms, 2),
                    success=False,
                ),
                error=failure_record,
                is_digital_pdf=False,
            )

    def _map_result_coordinates(
        self,
        ocr_result: OCRPageResult,
        preprocessed_page: PreprocessedDocumentPage,
    ) -> None:
        """
        Transform all token and line bounding boxes from processed coordinates
        back into pristine original image coordinates using Phase 4's CoordinateMapper.
        """
        # If no CoordinateMapper was attached to this page object, initialize a safe identity mapper
        if preprocessed_page._coord_mapper is None:
            proc_h, proc_w = 3508, 2480
            if preprocessed_page.processed_image_path.exists():
                img = cv2.imread(str(preprocessed_page.processed_image_path))
                if img is not None:
                    proc_h, proc_w = img.shape[:2]
            preprocessed_page.attach_coordinate_mapper(CoordinateMapper((proc_h, proc_w)))

        for word in ocr_result.words:
            orig_bbox = preprocessed_page.map_bbox_to_original(word.bbox_processed, clamp=True)
            word.bbox_original = orig_bbox

        for line in ocr_result.lines:
            orig_bbox = preprocessed_page.map_bbox_to_original(line.bbox_processed, clamp=True)
            line.bbox_original = orig_bbox

        for block in ocr_result.blocks:
            orig_bbox = preprocessed_page.map_bbox_to_original(block.bbox_processed, clamp=True)
            block.bbox_original = orig_bbox
