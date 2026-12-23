"""
Universal AI Document Intelligence Platform — Deterministic Mock OCR Engine
Simulated OCR engine generating reproducible, deterministic outputs for CI/CD,
regression testing, simulated failures, and resource-free development.
"""

import time
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from ocr.engine_interface import BaseOCREngine
from ocr.models import (
    OCRWord,
    OCRLine,
    OCRBlock,
    OCRPageResult,
    ConfidenceStatus,
    ExtractionMethod,
    EngineStatus,
    OCRProcessingMetadata,
    OrientationResolutionResult,
    OrientationHypothesis,
    OCRAuditRecord,
)
from configs.logging_config import logger


class MockOCREngine(BaseOCREngine):
    """
    Deterministic simulated OCR engine.
    Produces predictable words, lines, confidence values, and bounding boxes.
    Supports configurable simulated failures and availability states for testing.
    Never represents itself as a real neural OCR engine (is_mock=True).
    """

    def __init__(
        self,
        default_confidence: float = 0.95,
        simulate_failure: bool = False,
        available: bool = True,
        mock_orientation: int = 0,
        canned_lines: Optional[List[str]] = None,
    ):
        super().__init__(engine_name="MockOCREngine", version="1.0.0-mock")
        self.default_confidence = default_confidence
        self.simulate_failure = simulate_failure
        self.available = available
        self.mock_orientation = mock_orientation
        self.canned_lines = canned_lines or [
            "UNIVERSAL AI DOCUMENT INTELLIGENCE PLATFORM",
            "INVOICE NUMBER: INV-2026-9001",
            "TOTAL AMOUNT PAYABLE: INR 45,250.00",
        ]

    def is_available(self) -> bool:
        """Return configured availability state."""
        return self.available

    def get_engine_metadata(self) -> Dict[str, Any]:
        """Return diagnostic engine metadata."""
        return {
            "engine_name": self.engine_name,
            "version": self.version,
            "is_mock": True,
            "engine_status": EngineStatus.MOCK_FALLBACK.value,
            "available": self.available,
            "simulate_failure": self.simulate_failure,
            "default_confidence": self.default_confidence,
            "device": "cpu",
        }

    def detect_orientation(self, image: np.ndarray) -> Tuple[int, float]:
        """Return simulated orientation decision."""
        self.validate_image_input(image)
        if self.simulate_failure:
            raise RuntimeError("MockOCREngine simulated orientation detection failure")
        return self.mock_orientation, 0.95

    def extract_text(
        self,
        image: np.ndarray,
        page_number: int = 1,
        language: str = "en",
    ) -> OCRPageResult:
        """
        Execute deterministic mock OCR on input image.
        """
        start_time = time.perf_counter()
        self.validate_image_input(image)

        if not self.available:
            raise RuntimeError("MockOCREngine is marked as unavailable")

        if self.simulate_failure:
            raise RuntimeError("MockOCREngine simulated runtime extraction failure")

        h, w = image.shape[:2]

        ocr_words: List[OCRWord] = []
        ocr_lines: List[OCRLine] = []
        ocr_blocks: List[OCRBlock] = []

        y_offset = max(40.0, h * 0.25)
        line_height = min(40.0, h * 0.08)
        line_num = 1
        reading_idx = 1

        for line_str in self.canned_lines:
            tokens = line_str.split()
            if not tokens:
                continue

            x_offset = 60.0
            word_w = (w - 120.0) / max(1, len(tokens))

            line_words: List[OCRWord] = []
            for token in tokens:
                # Deterministic confidence based on token length
                token_conf = min(0.99, max(0.80, self.default_confidence - (len(token) % 5) * 0.02))
                w_proc = (x_offset, y_offset, word_w - 10.0, line_height - 10.0)
                # Mock assumes identity for original coordinates unless transformed by service
                w_orig = w_proc

                word_obj = OCRWord(
                    text=token,
                    confidence=round(token_conf, 4),
                    confidence_status=ConfidenceStatus.CALIBRATED,
                    bbox_processed=w_proc,
                    bbox_original=w_orig,
                    is_handwritten=False,
                )
                line_words.append(word_obj)
                ocr_words.append(word_obj)
                x_offset += word_w

            line_bbox = (60.0, y_offset, w - 120.0, line_height)
            line_obj = OCRLine(
                line_number=line_num,
                text=line_str,
                confidence=round(self.default_confidence, 4),
                confidence_status=ConfidenceStatus.CALIBRATED,
                words=line_words,
                bbox_processed=line_bbox,
                bbox_original=line_bbox,
                reading_order_index=reading_idx,
            )
            ocr_lines.append(line_obj)
            y_offset += (line_height + 20.0)
            line_num += 1
            reading_idx += 1

        block_bbox = (50.0, 40.0, w - 100.0, y_offset - 40.0)
        block_obj = OCRBlock(
            block_number=1,
            text="\n".join(self.canned_lines),
            lines=ocr_lines,
            bbox_processed=block_bbox,
            bbox_original=block_bbox,
            block_type="text",
        )
        ocr_blocks.append(block_obj)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        full_text = "\n".join(self.canned_lines)
        mean_conf = float(np.mean([w.confidence for w in ocr_words])) if ocr_words else self.default_confidence

        return OCRPageResult(
            page_number=page_number,
            raw_text=full_text,
            words=ocr_words,
            lines=ocr_lines,
            blocks=ocr_blocks,
            mean_confidence=round(mean_conf, 4),
            confidence_status=ConfidenceStatus.CALIBRATED,
            orientation=OrientationResolutionResult(
                resolved_angle=self.mock_orientation,
                confidence=0.95,
                confidence_status=ConfidenceStatus.CALIBRATED,
                hypotheses=[
                    OrientationHypothesis(angle=self.mock_orientation, score=0.95, reason="Mock deterministic decision"),
                    OrientationHypothesis(angle=(self.mock_orientation + 90) % 360, score=0.05, reason="Alternative"),
                ],
                is_ambiguous=False,
                verification_complete=True,
                source="mock_engine",
            ),
            metadata=OCRProcessingMetadata(
                engine_name=self.engine_name,
                engine_version=self.version,
                extraction_method=ExtractionMethod.MOCK_OCR,
                is_mock=True,
                engine_status=EngineStatus.MOCK_FALLBACK,
                degraded_reason="Deterministic mock simulation active",
                latency_ms=round(latency_ms, 2),
                language=language,
                device="cpu",
            ),
            engine_status=EngineStatus.MOCK_FALLBACK,
            degraded_reason="Deterministic mock simulation active",
            audit=OCRAuditRecord(
                page_number=page_number,
                engine_used=self.engine_name,
                extraction_method=ExtractionMethod.MOCK_OCR,
                total_words=len(ocr_words),
                total_lines=len(ocr_lines),
                mean_confidence=round(mean_conf, 4),
                latency_ms=round(latency_ms, 2),
                success=True,
            ),
            is_digital_pdf=False,
        )
