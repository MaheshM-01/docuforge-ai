"""
Universal AI Document Intelligence Platform — Born-Digital PDF Extractor
Extracts vector glyph text, word coordinates, font metadata, and reading structure
from born-digital PDFs using PyMuPDF (fitz) without neural OCR overhead.
Includes explicit PDF point-to-pixel coordinate conversion and scanned-page fallback detection.
"""

import time
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import fitz  # PyMuPDF
import numpy as np

from ocr.models import (
    OCRWord,
    OCRLine,
    OCRBlock,
    OCRPageResult,
    ConfidenceStatus,
    ExtractionMethod,
    OCRProcessingMetadata,
    OrientationResolutionResult,
    OrientationHypothesis,
    OCRAuditRecord,
    OCRFailure,
)
from configs.logging_config import logger


class PointPixelConverter:
    """
    Explicit mathematical coordinate converter between PDF points (72 DPI),
    original rendered image pixels, and normalized 300 DPI preprocessed pixels.

    Contract:
      - 1 PDF point = 1/72 inch.
      - At 72 DPI: 1 pt = 1 pixel.
      - At 150 DPI: 1 pt = (150 / 72) ≈ 2.0833 pixels.
      - At 300 DPI: 1 pt = (300 / 72) ≈ 4.1667 pixels.
      - When actual pixel dimensions (W_px, H_px) are known:
          scale_x = W_px / W_pt
          scale_y = H_px / H_pt
    """

    @staticmethod
    def points_to_pixels(
        bbox_pt: Tuple[float, float, float, float],
        page_size_pt: Tuple[float, float],
        target_size_px: Tuple[int, int],
    ) -> Tuple[float, float, float, float]:
        """
        Convert a bounding box from PDF points (x0, y0, x1, y1)
        to target pixel space (x, y, w, h).

        Args:
            bbox_pt: (x0, y0, x1, y1) in PDF points (72 DPI).
            page_size_pt: (width_pt, height_pt) of the PDF page.
            target_size_px: (width_px, height_px) of the rendered target image.

        Returns:
            (x, y, w, h) in pixel coordinates.
        """
        x0_pt, y0_pt, x1_pt, y1_pt = bbox_pt
        w_pt, h_pt = page_size_pt
        w_px, h_px = target_size_px

        if w_pt <= 0 or h_pt <= 0:
            raise ValueError(f"Invalid PDF page dimensions in points: {page_size_pt}")

        scale_x = float(w_px) / float(w_pt)
        scale_y = float(h_px) / float(h_pt)

        x_px = x0_pt * scale_x
        y_px = y0_pt * scale_y
        bw_px = (x1_pt - x0_pt) * scale_x
        bh_px = (y1_pt - y0_pt) * scale_y

        # Clamp width and height to positive values
        bw_px = max(0.0, bw_px)
        bh_px = max(0.0, bh_px)

        return (
            round(x_px, 2),
            round(y_px, 2),
            round(bw_px, 2),
            round(bh_px, 2),
        )

    @staticmethod
    def pixels_to_points(
        bbox_px: Tuple[float, float, float, float],
        target_size_px: Tuple[int, int],
        page_size_pt: Tuple[float, float],
    ) -> Tuple[float, float, float, float]:
        """
        Convert a bounding box from target pixel space (x, y, w, h)
        back to PDF points (x0, y0, x1, y1).
        """
        x_px, y_px, bw_px, bh_px = bbox_px
        w_px, h_px = target_size_px
        w_pt, h_pt = page_size_pt

        scale_x = float(w_pt) / float(w_px)
        scale_y = float(h_pt) / float(h_px)

        x0_pt = x_px * scale_x
        y0_pt = y_px * scale_y
        x1_pt = (x_px + bw_px) * scale_x
        y1_pt = (y_px + bh_px) * scale_y

        return (
            round(x0_pt, 2),
            round(y0_pt, 2),
            round(x1_pt, 2),
            round(y1_pt, 2),
        )


class DigitalExtractionAssessment:
    """Diagnostic report on whether digital PDF text is sufficient or requires OCR fallback."""
    def __init__(
        self,
        word_count: int,
        char_count: int,
        text_density: float,
        has_embedded_images: bool,
        image_area_coverage_pct: float,
        is_empty_page: bool,
        should_fallback_to_ocr: bool,
        fallback_reason: Optional[str] = None,
    ):
        self.word_count = word_count
        self.char_count = char_count
        self.text_density = text_density
        self.has_embedded_images = has_embedded_images
        self.image_area_coverage_pct = image_area_coverage_pct
        self.is_empty_page = is_empty_page
        self.should_fallback_to_ocr = should_fallback_to_ocr
        self.fallback_reason = fallback_reason


class BornDigitalPDFExtractor:
    """
    High-performance zero-OCR extractor leveraging PyMuPDF.
    Extracts native vector text with exact font metadata and reading order,
    and accurately diagnoses scanned/raster pages that require OCR fallback.
    """

    def __init__(
        self,
        min_words_threshold: int = 15,
        min_char_density: float = 0.0002,
        scanned_image_coverage_threshold: float = 0.50,
    ):
        self.min_words_threshold = min_words_threshold
        self.min_char_density = min_char_density
        self.scanned_image_coverage_threshold = scanned_image_coverage_threshold

    def assess_page(
        self,
        page: fitz.Page,
    ) -> DigitalExtractionAssessment:
        """
        Evaluate a PyMuPDF page to determine if native vector text is sufficient
        or if it is a scanned document needing fallback to OCR.
        """
        rect = page.rect
        page_area = rect.width * rect.height
        if page_area <= 0:
            return DigitalExtractionAssessment(
                word_count=0,
                char_count=0,
                text_density=0.0,
                has_embedded_images=False,
                image_area_coverage_pct=0.0,
                is_empty_page=True,
                should_fallback_to_ocr=True,
                fallback_reason="Invalid or zero-area PDF page rect",
            )

        # 1. Text density measurement
        raw_text = page.get_text()
        words = page.get_text("words")  # List of (x0, y0, x1, y1, word, block_no, line_no, word_no)
        word_count = len(words)
        char_count = len(raw_text.strip())
        text_density = float(char_count) / float(page_area)

        # 2. Check embedded images
        image_list = page.get_images(full=True)
        has_embedded_images = len(image_list) > 0
        total_img_area = 0.0

        for img_info in image_list:
            xref = img_info[0]
            try:
                img_rects = page.get_image_rects(xref)
                for r in img_rects:
                    total_img_area += (r.width * r.height)
            except Exception as e:
                logger.debug("BornDigitalPDFExtractor: Failed getting rects for xref %s: %s", xref, e)

        image_area_coverage = min(1.0, total_img_area / page_area) if page_area > 0 else 0.0

        # 3. Decision Logic
        is_empty = (word_count == 0 and char_count == 0 and not has_embedded_images)

        if is_empty:
            return DigitalExtractionAssessment(
                word_count=0,
                char_count=0,
                text_density=0.0,
                has_embedded_images=False,
                image_area_coverage_pct=0.0,
                is_empty_page=True,
                should_fallback_to_ocr=False,  # Genuinely empty blank page
                fallback_reason="Empty blank page detected",
            )

        # If there are NO embedded images and some characters exist, it is a pure digital page
        if not has_embedded_images and char_count > 0:
            return DigitalExtractionAssessment(
                word_count=word_count,
                char_count=char_count,
                text_density=round(text_density, 6),
                has_embedded_images=False,
                image_area_coverage_pct=0.0,
                is_empty_page=False,
                should_fallback_to_ocr=False,
                fallback_reason=None,
            )

        # Scanned page check: high image coverage + low native text
        if image_area_coverage >= self.scanned_image_coverage_threshold and word_count < self.min_words_threshold:
            return DigitalExtractionAssessment(
                word_count=word_count,
                char_count=char_count,
                text_density=round(text_density, 6),
                has_embedded_images=has_embedded_images,
                image_area_coverage_pct=round(image_area_coverage * 100.0, 2),
                is_empty_page=False,
                should_fallback_to_ocr=True,
                fallback_reason=(
                    f"Scanned image-dominant page: {image_area_coverage*100:.1f}% image coverage "
                    f"with only {word_count} vector words"
                ),
            )

        # Low text density without images
        if word_count < self.min_words_threshold and text_density < self.min_char_density:
            return DigitalExtractionAssessment(
                word_count=word_count,
                char_count=char_count,
                text_density=round(text_density, 6),
                has_embedded_images=has_embedded_images,
                image_area_coverage_pct=round(image_area_coverage * 100.0, 2),
                is_empty_page=False,
                should_fallback_to_ocr=True,
                fallback_reason=f"Insufficient digital text: word_count={word_count}, density={text_density:.6f}",
            )

        # Native vector text is abundant and authoritative
        return DigitalExtractionAssessment(
            word_count=word_count,
            char_count=char_count,
            text_density=round(text_density, 6),
            has_embedded_images=has_embedded_images,
            image_area_coverage_pct=round(image_area_coverage * 100.0, 2),
            is_empty_page=False,
            should_fallback_to_ocr=False,
            fallback_reason=None,
        )

    def extract_page(
        self,
        pdf_path: Path,
        page_number: int = 1,
        target_size_px: Tuple[int, int] = (2480, 3508),  # Standard 300 DPI A4
        orig_size_px: Optional[Tuple[int, int]] = None,
    ) -> Tuple[OCRPageResult, DigitalExtractionAssessment]:
        """
        Extract structured vector text, words, lines, and blocks from a PDF page.

        Args:
            pdf_path: Path to the target PDF document.
            page_number: 1-based page index.
            target_size_px: (W, H) of 300 DPI preprocessed image space.
            orig_size_px: (W, H) of pristine original rendered image space. Defaults to target_size_px if None.

        Returns:
            Tuple of (OCRPageResult, DigitalExtractionAssessment).
        """
        start_time = time.perf_counter()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        doc = fitz.open(str(pdf_path))
        try:
            total_pages = len(doc)
            if page_number < 1 or page_number > total_pages:
                raise IndexError(f"Page number {page_number} out of range (1..{total_pages})")

            page = doc[page_number - 1]
            rect = page.rect
            page_size_pt = (rect.width, rect.height)
            orig_px = orig_size_px or target_size_px

            assessment = self.assess_page(page)

            # If page is empty or requires OCR fallback, return empty/degraded digital result
            if assessment.should_fallback_to_ocr or assessment.is_empty_page:
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                empty_res = OCRPageResult(
                    page_number=page_number,
                    raw_text="",
                    words=[],
                    lines=[],
                    blocks=[],
                    mean_confidence=None,
                    confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                    orientation=OrientationResolutionResult(
                        resolved_angle=0,
                        confidence=None,
                        confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                        hypotheses=[OrientationHypothesis(angle=0, score=1.0, reason="Default upright for PDF")],
                        is_ambiguous=False,
                        verification_complete=True,
                    ),
                    metadata=OCRProcessingMetadata(
                        engine_name="PyMuPDF_VectorExtractor",
                        engine_version=fitz.__version__,
                        extraction_method=ExtractionMethod.BORN_DIGITAL,
                        is_mock=False,
                        latency_ms=round(latency_ms, 2),
                    ),
                    is_digital_pdf=True,
                )
                return empty_res, assessment

            # Extract structured text using page.get_text("dict")
            page_dict = page.get_text("dict")
            ocr_words: List[OCRWord] = []
            ocr_lines: List[OCRLine] = []
            ocr_blocks: List[OCRBlock] = []

            line_idx = 1
            reading_idx = 1
            full_text_lines: List[str] = []

            for b_idx, block in enumerate(page_dict.get("blocks", []), start=1):
                if block.get("type") != 0:  # 0 is text block, 1 is image block
                    continue

                b_bbox_pt = tuple(block.get("bbox", (0, 0, 0, 0)))
                b_bbox_proc = PointPixelConverter.points_to_pixels(b_bbox_pt, page_size_pt, target_size_px)
                b_bbox_orig = PointPixelConverter.points_to_pixels(b_bbox_pt, page_size_pt, orig_px)

                block_lines: List[OCRLine] = []
                block_text_parts: List[str] = []

                for line in block.get("lines", []):
                    l_bbox_pt = tuple(line.get("bbox", (0, 0, 0, 0)))
                    l_bbox_proc = PointPixelConverter.points_to_pixels(l_bbox_pt, page_size_pt, target_size_px)
                    l_bbox_orig = PointPixelConverter.points_to_pixels(l_bbox_pt, page_size_pt, orig_px)

                    line_words: List[OCRWord] = []
                    line_text_parts: List[str] = []

                    for span in line.get("spans", []):
                        span_text = span.get("text", "")
                        font_name = span.get("font")
                        font_size = span.get("size")
                        font_flags = span.get("flags")

                        # Split span text into whitespace-delimited words
                        span_words = span_text.split()
                        if not span_words:
                            continue

                        # Approximate word boxes within span
                        span_bbox_pt = span.get("bbox", l_bbox_pt)
                        s_x0, s_y0, s_x1, s_y1 = span_bbox_pt
                        total_span_w = s_x1 - s_x0
                        word_w = total_span_w / max(1, len(span_words))

                        cur_wx0 = s_x0
                        for w_str in span_words:
                            w_pt = (cur_wx0, s_y0, cur_wx0 + word_w, s_y1)
                            w_proc = PointPixelConverter.points_to_pixels(w_pt, page_size_pt, target_size_px)
                            w_orig = PointPixelConverter.points_to_pixels(w_pt, page_size_pt, orig_px)

                            word_obj = OCRWord(
                                text=w_str,
                                confidence=None,  # Explicitly None for born-digital text
                                confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                                bbox_processed=w_proc,
                                bbox_original=w_orig,
                                font_name=font_name,
                                font_size=round(float(font_size), 2) if font_size else None,
                                font_flags=font_flags,
                                is_handwritten=False,
                            )
                            line_words.append(word_obj)
                            ocr_words.append(word_obj)
                            line_text_parts.append(w_str)
                            cur_wx0 += word_w

                    if line_words:
                        line_str = " ".join(line_text_parts)
                        avg_pt = (
                            round(sum(w.font_size for w in line_words if w.font_size) / max(1, sum(1 for w in line_words if w.font_size)), 1)
                            if any(w.font_size for w in line_words)
                            else round(l_bbox_proc[3] * (72.0 / 300.0), 1)
                        )
                        if avg_pt <= 8.5:
                            cat = "fine_print"
                        elif avg_pt <= 13.5:
                            cat = "body_text"
                        elif avg_pt <= 18.5:
                            cat = "subheading"
                        else:
                            cat = "heading"

                        line_obj = OCRLine(
                            line_number=line_idx,
                            text=line_str,
                            confidence=None,
                            confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                            words=line_words,
                            bbox_processed=l_bbox_proc,
                            bbox_original=l_bbox_orig,
                            reading_order_index=reading_idx,
                            font_size_pt=avg_pt,
                            font_height_px=round(float(l_bbox_proc[3]), 2),
                            font_size_category=cat,
                        )
                        ocr_lines.append(line_obj)
                        block_lines.append(line_obj)
                        block_text_parts.append(line_str)
                        full_text_lines.append(line_str)
                        line_idx += 1
                        reading_idx += 1

                if block_lines:
                    block_obj = OCRBlock(
                        block_number=b_idx,
                        text="\n".join(block_text_parts),
                        lines=block_lines,
                        bbox_processed=b_bbox_proc,
                        bbox_original=b_bbox_orig,
                        block_type="text",
                    )
                    ocr_blocks.append(block_obj)

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            full_raw_text = "\n".join(full_text_lines)

            # Build result contract
            page_result = OCRPageResult(
                page_number=page_number,
                raw_text=full_raw_text,
                words=ocr_words,
                lines=ocr_lines,
                blocks=ocr_blocks,
                mean_confidence=None,
                confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                orientation=OrientationResolutionResult(
                    resolved_angle=0,
                    confidence=None,
                    confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
                    hypotheses=[OrientationHypothesis(angle=0, score=1.0, reason="Native PDF upright coordinate system")],
                    is_ambiguous=False,
                    verification_complete=True,
                ),
                metadata=OCRProcessingMetadata(
                    engine_name="PyMuPDF_VectorExtractor",
                    engine_version=fitz.__version__,
                    extraction_method=ExtractionMethod.BORN_DIGITAL,
                    is_mock=False,
                    latency_ms=round(latency_ms, 2),
                ),
                audit=OCRAuditRecord(
                    page_number=page_number,
                    engine_used="PyMuPDF_VectorExtractor",
                    extraction_method=ExtractionMethod.BORN_DIGITAL,
                    total_words=len(ocr_words),
                    total_lines=len(ocr_lines),
                    mean_confidence=None,
                    latency_ms=round(latency_ms, 2),
                    success=True,
                ),
                is_digital_pdf=True,
            )

            logger.info(
                "Digital extraction complete for PDF page %d: %d words, %d lines in %.1f ms",
                page_number, len(ocr_words), len(ocr_lines), latency_ms,
            )
            return page_result, assessment

        finally:
            doc.close()
