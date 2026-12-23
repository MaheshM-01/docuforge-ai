"""
Universal AI Document Intelligence Platform — Master Extraction Service
Coordinates Phase 5B OCR tokens with Phase 5C structural extractors:
  - Dual-engine Table Extractor (Lattice & Borderless)
  - Morphological Comb-Box Segmenter (Boxed numeric fields)
  - Optical Mark Recognition (OMR Checkboxes & Radio options)
  - Visual Evidence Cropper (Stamps, Seals, Signatures, Photo candidates)
  - Optional Multimodal VLM Adapter
Guarantees resilience: a failure in any individual detector logs a non-fatal error
and allows remaining detectors to complete without crashing document batches.
"""

import time
from pathlib import Path
from typing import Optional, Dict, Any, List
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from ocr.models import OCRPageResult
from ocr.ocr_service import OCRService
from extraction.models import (
    StructuredPageExtractionResult,
    ExtractedTable,
    ExtractedCombField,
    ExtractedCheckbox,
    VisualEvidenceItem,
    VLMStructuredResponse,
)
from extraction.table_extractor import TableExtractor
from extraction.comb_segmenter import CombSegmenter
from extraction.omr_detector import OMRDetector
from extraction.visual_cropper import VisualCropper
from extraction.vlm_engine import VLMEngineAdapter
from configs.logging_config import logger


class MasterExtractionService:
    """
    Unified Phase 5 Extraction Coordinator.
    Runs OCR recognition, structural layout analysis, comb segmentation,
    OMR checkbox detection, and visual evidence cropping under a single resilient API.
    """

    def __init__(
        self,
        ocr_service: Optional[OCRService] = None,
        table_extractor: Optional[TableExtractor] = None,
        comb_segmenter: Optional[CombSegmenter] = None,
        omr_detector: Optional[OMRDetector] = None,
        visual_cropper: Optional[VisualCropper] = None,
        vlm_adapter: Optional[VLMEngineAdapter] = None,
        evidence_storage_dir: Optional[Path] = None,
    ):
        self.ocr_service = ocr_service or OCRService()
        self.table_extractor = table_extractor or TableExtractor()
        self.comb_segmenter = comb_segmenter or CombSegmenter(evidence_storage_dir=evidence_storage_dir)
        self.omr_detector = omr_detector or OMRDetector()
        self.visual_cropper = visual_cropper or VisualCropper(output_storage_dir=evidence_storage_dir)
        self.vlm_adapter = vlm_adapter or VLMEngineAdapter()

    def extract_structured_page(
        self,
        preprocessed_page: PreprocessedDocumentPage,
        ocr_result: Optional[OCRPageResult] = None,
        pdf_source_path: Optional[Path] = None,
        enable_tables: bool = True,
        enable_combs: bool = True,
        enable_omr: bool = True,
        enable_visual_evidence: bool = True,
        enable_vlm: bool = False,
        save_evidence_crops: bool = True,
    ) -> StructuredPageExtractionResult:
        """
        Execute full multi-tier extraction on a preprocessed document page.

        Args:
            preprocessed_page: PreprocessedDocumentPage from Phase 4.
            ocr_result: Optional pre-computed OCRPageResult (reuses OCR if provided).
            pdf_source_path: Optional original PDF path for native digital vector extraction.
            enable_tables: Toggle table extraction.
            enable_combs: Toggle comb-box segmentation.
            enable_omr: Toggle checkbox and radio detection.
            enable_visual_evidence: Toggle stamp, signature, and photo proposals.
            enable_vlm: Toggle optional multimodal VLM adapter.
            save_evidence_crops: Whether to persist cropped evidence files to disk.

        Returns:
            StructuredPageExtractionResult with all extracted entities and dual bounding boxes.
        """
        start_time = time.perf_counter()
        page_num = preprocessed_page.page_number
        detector_errors: Dict[str, str] = {}

        # -------------------------------------------------------------
        # 1. Base OCR Processing (Reused if provided)
        # -------------------------------------------------------------
        if ocr_result is not None:
            active_ocr = ocr_result
        else:
            try:
                active_ocr = self.ocr_service.process_page(
                    preprocessed_page=preprocessed_page,
                    pdf_source_path=pdf_source_path,
                )
            except Exception as e:
                logger.error("OCR execution failed in MasterExtractionService: %s", e, exc_info=True)
                detector_errors["ocr"] = str(e)
                # Create empty fallback OCR result
                from ocr.models import OCRProcessingMetadata, ExtractionMethod, OrientationResolutionResult
                active_ocr = OCRPageResult(
                    page_number=page_num,
                    raw_text="",
                    orientation=OrientationResolutionResult(resolved_angle=0),
                    metadata=OCRProcessingMetadata(
                        engine_name="FailedOCR",
                        extraction_method=ExtractionMethod.FALLBACK,
                        latency_ms=0.0,
                    ),
                )

        # -------------------------------------------------------------
        # 2. Load Processed Image Array
        # -------------------------------------------------------------
        image_bgr = None
        if preprocessed_page.processed_image_path.exists():
            image_bgr = cv2.imread(str(preprocessed_page.processed_image_path), cv2.IMREAD_COLOR)

        if image_bgr is None:
            detector_errors["image_load"] = f"Failed to load image from {preprocessed_page.processed_image_path}"
            total_latency = (time.perf_counter() - start_time) * 1000.0
            return StructuredPageExtractionResult(
                page_number=page_num,
                ocr_result=active_ocr,
                tables=[],
                comb_fields=[],
                checkboxes=[],
                visual_evidence=[],
                vlm_data=None,
                processing_latency_ms=round(total_latency, 2),
                detector_errors=detector_errors,
            )

        # -------------------------------------------------------------
        # 3. Table Extraction (Lattice & Borderless)
        # -------------------------------------------------------------
        extracted_tables: List[ExtractedTable] = []
        if enable_tables:
            try:
                extracted_tables = self.table_extractor.extract_tables(
                    image_bgr_or_gray=image_bgr,
                    ocr_result=active_ocr,
                    preprocessed_page=preprocessed_page,
                )
            except Exception as e:
                logger.warning("Table extraction error on page %d: %s", page_num, e)
                detector_errors["tables"] = str(e)

        # -------------------------------------------------------------
        # 4. Comb-Box Character Segmentation
        # -------------------------------------------------------------
        extracted_combs: List[ExtractedCombField] = []
        if enable_combs:
            try:
                extracted_combs = self.comb_segmenter.detect_and_segment_combs(
                    image_bgr_or_gray=image_bgr,
                    preprocessed_page=preprocessed_page,
                    save_character_crops=save_evidence_crops,
                )
            except Exception as e:
                logger.warning("Comb segmentation error on page %d: %s", page_num, e)
                detector_errors["combs"] = str(e)

        # -------------------------------------------------------------
        # 5. OMR Checkbox & Radio Detection
        # -------------------------------------------------------------
        extracted_checkboxes: List[ExtractedCheckbox] = []
        if enable_omr:
            try:
                extracted_checkboxes = self.omr_detector.detect_checkboxes(
                    image_bgr_or_gray=image_bgr,
                    ocr_result=active_ocr,
                    preprocessed_page=preprocessed_page,
                )
            except Exception as e:
                logger.warning("OMR detector error on page %d: %s", page_num, e)
                detector_errors["omr"] = str(e)

        # -------------------------------------------------------------
        # 6. Visual Evidence Cropping (Stamps, Signatures, Photos)
        # -------------------------------------------------------------
        visual_evidence: List[VisualEvidenceItem] = []
        if enable_visual_evidence:
            try:
                visual_evidence = self.visual_cropper.extract_visual_evidence(
                    image_bgr=image_bgr,
                    ocr_result=active_ocr,
                    preprocessed_page=preprocessed_page,
                    save_crops=save_evidence_crops,
                )
            except Exception as e:
                logger.warning("Visual cropper error on page %d: %s", page_num, e)
                detector_errors["visual_evidence"] = str(e)

        # -------------------------------------------------------------
        # 7. Optional VLM Inference
        # -------------------------------------------------------------
        vlm_response: Optional[VLMStructuredResponse] = None
        if enable_vlm:
            try:
                vlm_response = self.vlm_adapter.process_page(
                    image_bgr=image_bgr,
                    page_number=page_num,
                )
            except Exception as e:
                logger.warning("VLM inference error on page %d: %s", page_num, e)
                detector_errors["vlm"] = str(e)

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "Page %d structured extraction complete: %d tables, %d combs, %d checkboxes, %d evidence items in %.1f ms",
            page_num,
            len(extracted_tables),
            len(extracted_combs),
            len(extracted_checkboxes),
            len(visual_evidence),
            total_latency_ms,
        )

        return StructuredPageExtractionResult(
            page_number=page_num,
            ocr_result=active_ocr,
            tables=extracted_tables,
            comb_fields=extracted_combs,
            checkboxes=extracted_checkboxes,
            visual_evidence=visual_evidence,
            vlm_data=vlm_response,
            processing_latency_ms=round(total_latency_ms, 2),
            detector_errors=detector_errors,
        )
