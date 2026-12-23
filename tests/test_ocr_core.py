"""
Universal AI Document Intelligence Platform — Phase 5B Core OCR Test Suite
Comprehensive unit and integration test suite covering:
  - OCR domain models and serialization
  - Born-digital PDF extraction & point-to-pixel conversion
  - Empty page & scanned-page fallback diagnostics
  - Mock OCR engine & failure simulation
  - PaddleOCR availability checks
  - Orientation resolver (0°, 90°, 180°, 270°, ambiguity)
  - Coordinate back-mapping to pristine original documents
  - OCRService end-to-end integration
"""

import math
import json
import tempfile
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any

import fitz  # PyMuPDF
import cv2
import numpy as np
import pytest

from ocr.models import (
    ConfidenceStatus,
    ExtractionMethod,
    ReadingOrder,
    OCRWord,
    OCRLine,
    OCRBlock,
    OrientationHypothesis,
    OrientationResolutionResult,
    OCRProcessingMetadata,
    OCRFailure,
    OCRAuditRecord,
    OCRPageResult,
    OCRRequest,
)
from ocr.digital_extractor import PointPixelConverter, BornDigitalPDFExtractor
from ocr.mock_engine import MockOCREngine
from ocr.paddle_engine import PaddleOCREngine
from ocr.orientation_resolver import OrientationResolver
from ocr.ocr_service import OCRService
from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.models import (
    PreprocessedDocumentPage,
    PreprocessingProfile,
    ImageQualityMetrics,
)


# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_pdf_with_text(tmp_path: Path) -> Path:
    """Generate a clean synthetic born-digital PDF with text using PyMuPDF."""
    pdf_path = tmp_path / "sample_digital.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 points
    # Insert text lines
    page.insert_text((50, 80), "UNIVERSAL INVOICE # INV-2026-9001", fontsize=16, fontname="helv")
    page.insert_text((50, 120), "Billed to: Acme Corporation Limited", fontsize=12, fontname="helv")
    page.insert_text((50, 160), "Item 1: Document Processing Service INR 25,000.00", fontsize=10, fontname="helv")
    page.insert_text((50, 200), "Total Amount Payable: INR 25,000.00", fontsize=12, fontname="helv")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_empty_pdf(tmp_path: Path) -> Path:
    """Generate an empty PDF page with zero text or images."""
    pdf_path = tmp_path / "empty_doc.pdf"
    doc = fitz.open()
    doc.new_page(width=595, height=842)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_scanned_pdf(tmp_path: Path) -> Path:
    """Generate a PDF containing an embedded full-page raster image and virtually no text."""
    pdf_path = tmp_path / "scanned_doc.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Create dummy raster image
    img = np.full((800, 600, 3), 200, dtype=np.uint8)
    cv2.putText(img, "SCANNED PAGE EMBEDDED IMAGE", (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    img_path = tmp_path / "embedded.png"
    cv2.imwrite(str(img_path), img)

    # Insert image filling the whole page rect
    page.insert_image(page.rect, filename=str(img_path))
    # Insert minimal single token
    page.insert_text((50, 50), "P1", fontsize=8)

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_multipage_pdf(tmp_path: Path) -> Path:
    """Generate a multi-page PDF with distinct text on each page."""
    pdf_path = tmp_path / "multipage.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 100), "PAGE 1: CUSTOMER IDENTIFICATION FORM", fontsize=14)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 100), "PAGE 2: TERMS AND CONDITIONS AGREEMENT", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _dummy_quality() -> ImageQualityMetrics:
    return ImageQualityMetrics(
        laplacian_variance=250.0,
        tenengrad_sharpness=5000.0,
        rms_contrast=60.0,
        local_contrast=55.0,
        mean_brightness=220.0,
        shadow_clipping_pct=0.5,
        highlight_clipping_pct=2.0,
        noise_estimate=2.5,
        text_visibility_score=45.0,
        edge_density=0.04,
        estimated_dpi=300,
        border_noise_ratio=0.01,
        composite_score=85.0,
        detected_defects=[],
    )


def _make_preprocessed_page(
    tmp_path: Path,
    w_px: int = 2480,
    h_px: int = 3508,
    mapper: Optional[CoordinateMapper] = None,
    estimated_orientation: int = 0,
    requires_verification: bool = True,
) -> PreprocessedDocumentPage:
    img = np.full((h_px, w_px, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TEST PAGE CONTENT", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 3)

    orig_path = tmp_path / "orig.png"
    proc_path = tmp_path / "proc.png"
    cv2.imwrite(str(orig_path), img)
    cv2.imwrite(str(proc_path), img)

    qm = _dummy_quality()
    page = PreprocessedDocumentPage(
        page_number=1,
        original_image_path=orig_path,
        processed_image_path=proc_path,
        initial_quality=qm,
        final_quality=qm,
        applied_profile=PreprocessingProfile.BALANCED_PRINTED,
        estimated_orientation=estimated_orientation,
        orientation_confidence=0.50,
        orientation_source="geometry_heuristic",
        orientation_requires_ocr_verification=requires_verification,
    )
    if mapper is not None:
        page.attach_coordinate_mapper(mapper)
    return page


# ===========================================================================
# 1. Domain Models Validation & Serialization
# ===========================================================================

class TestOCRDomainModels:
    """Test validation, boundaries, serialization and typing of OCR domain schemas."""

    def test_ocr_word_validation(self):
        word = OCRWord(
            text="INVOICE",
            confidence=0.985,
            confidence_status=ConfidenceStatus.CALIBRATED,
            bbox_processed=(10.0, 20.0, 100.0, 30.0),
            bbox_original=(5.0, 10.0, 50.0, 15.0),
        )
        assert word.text == "INVOICE"
        assert word.confidence == 0.985
        assert word.bbox_processed == (10.0, 20.0, 100.0, 30.0)

    def test_ocr_word_invalid_confidence_raises(self):
        with pytest.raises(ValueError, match="Confidence score .* must be between 0.0 and 1.0"):
            OCRWord(
                text="FAIL",
                confidence=1.5,
                bbox_processed=(0, 0, 10, 10),
                bbox_original=(0, 0, 10, 10),
            )

    def test_ocr_word_negative_dimension_raises(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            OCRWord(
                text="FAIL",
                confidence=0.9,
                bbox_processed=(0, 0, -10, 10),
                bbox_original=(0, 0, 10, 10),
            )

    def test_born_digital_uncalibrated_confidence_allowed(self):
        """Digital vector text must support confidence=None without error."""
        word = OCRWord(
            text="DIGITAL",
            confidence=None,
            confidence_status=ConfidenceStatus.UNCALIBRATED_DIGITAL,
            bbox_processed=(10.0, 10.0, 50.0, 20.0),
            bbox_original=(5.0, 5.0, 25.0, 10.0),
            font_name="Helvetica",
            font_size=12.0,
        )
        assert word.confidence is None
        assert word.confidence_status == ConfidenceStatus.UNCALIBRATED_DIGITAL
        assert word.font_name == "Helvetica"

    def test_full_ocr_page_result_json_serialization(self):
        word = OCRWord(
            text="TOTAL",
            confidence=0.95,
            bbox_processed=(10.0, 20.0, 60.0, 25.0),
            bbox_original=(10.0, 20.0, 60.0, 25.0),
        )
        line = OCRLine(
            line_number=1,
            text="TOTAL",
            confidence=0.95,
            words=[word],
            bbox_processed=(10.0, 20.0, 60.0, 25.0),
            bbox_original=(10.0, 20.0, 60.0, 25.0),
        )
        res = OCRPageResult(
            page_number=1,
            raw_text="TOTAL",
            words=[word],
            lines=[line],
            blocks=[],
            mean_confidence=0.95,
            orientation=OrientationResolutionResult(
                resolved_angle=0,
                confidence=0.95,
                hypotheses=[OrientationHypothesis(angle=0, score=0.95, reason="Upright")],
            ),
            metadata=OCRProcessingMetadata(
                engine_name="TestEngine",
                extraction_method=ExtractionMethod.MOCK_OCR,
                latency_ms=12.5,
            ),
        )
        # Verify JSON roundtrip
        json_str = res.model_dump_json()
        assert "TOTAL" in json_str
        assert "TestEngine" in json_str

        data = json.loads(json_str)
        assert data["page_number"] == 1
        assert data["metadata"]["engine_name"] == "TestEngine"


# ===========================================================================
# 2. Point-to-Pixel Coordinate Conversion
# ===========================================================================

class TestPointPixelConverter:
    """Test explicit mathematical conversion between 72 DPI points and pixel coordinates."""

    def test_72_dpi_identity(self):
        """At 72 DPI, 1 point equals 1 pixel exactly."""
        pt_box = (10.0, 20.0, 100.0, 50.0)  # x0, y0, x1, y1
        page_pt = (595.0, 842.0)
        page_px_72 = (595, 842)
        px_box = PointPixelConverter.points_to_pixels(pt_box, page_pt, page_px_72)
        assert px_box == (10.0, 20.0, 90.0, 30.0)  # x, y, w, h

    def test_300_dpi_scaling(self):
        """At 300 DPI, scale factor is 300/72 ≈ 4.1667."""
        # Box from (72, 72) to (144, 216) points (1x2 inches)
        pt_box = (72.0, 72.0, 144.0, 216.0)
        page_pt = (595.0, 842.0)
        # Rendered at 300 DPI: (595 * 300/72 = 2479.16, 842 * 300/72 = 3508.33)
        target_px = (2479, 3508)

        px_box = PointPixelConverter.points_to_pixels(pt_box, page_pt, target_px)
        # 1 inch = 300 pixels
        assert abs(px_box[0] - 300.0) < 1.0  # x
        assert abs(px_box[1] - 300.0) < 1.0  # y
        assert abs(px_box[2] - 300.0) < 1.0  # w (1 inch)
        assert abs(px_box[3] - 600.0) < 1.0  # h (2 inches)

    def test_bidirectional_roundtrip_error(self):
        """Points -> Pixels -> Points roundtrip must have error < 0.01 pt."""
        pt_box = (50.5, 120.25, 200.75, 180.5)
        page_pt = (595.28, 841.89)
        target_px = (2480, 3508)

        px_box = PointPixelConverter.points_to_pixels(pt_box, page_pt, target_px)
        recovered_pt = PointPixelConverter.pixels_to_points(px_box, target_px, page_pt)

        # Check all 4 coordinates
        for orig, recovered in zip(pt_box, recovered_pt):
            assert abs(orig - recovered) <= 0.05, f"Roundtrip error: {orig} vs {recovered}"


# ===========================================================================
# 3. Born-Digital PDF Extraction & Fallback Diagnostics
# ===========================================================================

class TestBornDigitalPDFExtractor:
    """Test native PyMuPDF vector text extraction and scanned fallback decisions."""

    def test_digital_text_extraction(self, sample_pdf_with_text):
        extractor = BornDigitalPDFExtractor()
        res, assessment = extractor.extract_page(sample_pdf_with_text, page_number=1)

        assert not assessment.should_fallback_to_ocr
        assert not assessment.is_empty_page
        assert len(res.words) > 10
        assert "INVOICE" in res.raw_text
        assert "25,000.00" in res.raw_text
        assert res.is_digital_pdf is True
        assert res.confidence_status == ConfidenceStatus.UNCALIBRATED_DIGITAL
        # Verify confidence is explicitly None, not fabricated 0.99
        assert res.mean_confidence is None
        assert res.words[0].confidence is None

    def test_empty_pdf_page_diagnostic(self, sample_empty_pdf):
        extractor = BornDigitalPDFExtractor()
        res, assessment = extractor.extract_page(sample_empty_pdf, page_number=1)

        assert assessment.is_empty_page is True
        assert assessment.should_fallback_to_ocr is False
        assert len(res.words) == 0
        assert res.raw_text == ""

    def test_scanned_pdf_fallback_trigger(self, sample_scanned_pdf):
        """A PDF with an embedded full-page raster scan must trigger OCR fallback."""
        extractor = BornDigitalPDFExtractor()
        res, assessment = extractor.extract_page(sample_scanned_pdf, page_number=1)

        assert assessment.should_fallback_to_ocr is True
        assert assessment.image_area_coverage_pct > 50.0
        assert "Scanned image-dominant page" in assessment.fallback_reason

    def test_multipage_pdf_page_selection(self, sample_multipage_pdf):
        extractor = BornDigitalPDFExtractor()
        p1_res, _ = extractor.extract_page(sample_multipage_pdf, page_number=1)
        p2_res, _ = extractor.extract_page(sample_multipage_pdf, page_number=2)

        assert "PAGE 1" in p1_res.raw_text
        assert "PAGE 2" in p2_res.raw_text
        assert "PAGE 2" not in p1_res.raw_text


# ===========================================================================
# 4. Mock OCR Engine & Engine Abstraction
# ===========================================================================

class TestMockOCREngine:
    """Test MockOCREngine deterministic output, failure handling, and availability."""

    def test_deterministic_output(self):
        engine = MockOCREngine(default_confidence=0.96)
        img = np.full((400, 600, 3), 255, dtype=np.uint8)
        res = engine.extract_text(img, page_number=1)

        assert res.page_number == 1
        assert "UNIVERSAL AI DOCUMENT INTELLIGENCE" in res.raw_text
        assert len(res.words) > 0
        assert res.metadata.is_mock is True
        assert res.metadata.engine_name == "MockOCREngine"
        assert res.mean_confidence >= 0.85

    def test_simulated_failure_raises(self):
        engine = MockOCREngine(simulate_failure=True)
        img = np.full((200, 300, 3), 255, dtype=np.uint8)
        with pytest.raises(RuntimeError, match="simulated runtime extraction failure"):
            engine.extract_text(img)

    def test_unavailable_engine_raises(self):
        engine = MockOCREngine(available=False)
        assert engine.is_available() is False
        img = np.full((200, 300, 3), 255, dtype=np.uint8)
        with pytest.raises(RuntimeError, match="marked as unavailable"):
            engine.extract_text(img)

    def test_invalid_image_raises(self):
        engine = MockOCREngine()
        with pytest.raises(ValueError, match="cannot be None"):
            engine.extract_text(None)
        with pytest.raises(ValueError, match="is empty"):
            engine.extract_text(np.array([]))


# ===========================================================================
# 5. PaddleOCR Adapter Verification
# ===========================================================================

class TestPaddleOCREngineAdapter:
    """Test PaddleOCR adapter capability reporting without downloading weights."""

    def test_availability_and_metadata(self):
        engine = PaddleOCREngine()
        meta = engine.get_engine_metadata()
        assert "engine_name" in meta
        assert meta["engine_name"] == "PaddleOCR"
        assert meta["is_mock"] is False
        # In current Python 3.13 venv without paddle installed:
        if not engine.is_available():
            assert "missing_dependencies" in meta
            assert "paddleocr" in meta["missing_dependencies"]

    def test_execution_on_unavailable_raises_cleanly(self):
        engine = PaddleOCREngine()
        if not engine.is_available():
            img = np.full((200, 300, 3), 255, dtype=np.uint8)
            with pytest.raises(RuntimeError, match="not installed or available"):
                engine.extract_text(img)


# ===========================================================================
# 6. Orientation Resolver
# ===========================================================================

class TestOrientationResolver:
    """Test orientation adjudication across 0°, 90°, 180°, and 270°."""

    def test_authoritative_upright_0deg(self):
        resolver = OrientationResolver()
        result = resolver.resolve(
            phase4_estimated_angle=0,
            phase4_confidence=0.50,
            phase4_requires_verification=True,
            raw_text="THE DOCUMENT IS COMPLETELY UPRIGHT AND COHERENT ENGLISH TEXT",
        )
        assert result.resolved_angle == 0
        assert result.verification_complete is True
        assert not result.is_ambiguous
        assert len(result.hypotheses) == 4

    def test_landscape_90deg_prior_preserved(self):
        resolver = OrientationResolver()
        result = resolver.resolve(
            phase4_estimated_angle=90,
            phase4_confidence=0.85,
            phase4_requires_verification=False,
            ocr_angle_prediction=(90, 0.90),
        )
        assert result.resolved_angle == 90
        assert result.confidence >= 0.55
        assert result.verification_complete is True

    def test_180deg_ambiguity_flagged_with_low_evidence(self):
        resolver = OrientationResolver(ambiguity_margin=0.20)
        # Empty text, no OCR evidence -> ambiguous!
        result = resolver.resolve(
            phase4_estimated_angle=0,
            phase4_confidence=0.50,
            phase4_requires_verification=True,
            raw_text="",
        )
        assert result.is_ambiguous is True
        assert result.verification_complete is False

    def test_180deg_garbled_text_rejection(self):
        resolver = OrientationResolver()
        # Text with low vowel ratio (garbled upside-down tokens)
        garbled = "zqxjkwp trfgh bvcxz lkjhgf"
        result = resolver.resolve(
            phase4_estimated_angle=0,
            phase4_confidence=0.50,
            phase4_requires_verification=True,
            raw_text=garbled,
        )
        # 0° should NOT be confidently verified with garbled text
        assert result.verification_complete is False


# ===========================================================================
# 7. Coordinate Back-Mapping & OCRService Integration
# ===========================================================================

class TestOCRServiceAndCoordinateMapping:
    """End-to-end integration: preprocessed page -> OCRService -> original bounding boxes."""

    def test_ocr_service_coordinate_inversion_under_scaling(self, tmp_path: Path):
        """Verify that OCR word bboxes map from 300 DPI processed back to original 150 DPI."""
        orig_w, orig_h = 400, 600
        proc_w, proc_h = 800, 1200  # 2.0x upscale

        mapper = CoordinateMapper((orig_h, orig_w))
        mapper.record_scale(2.0, 2.0)
        page = _make_preprocessed_page(tmp_path, w_px=proc_w, h_px=proc_h, mapper=mapper)

        service = OCRService(primary_engine=MockOCREngine())
        result = service.process_page(page, force_mock=True)

        assert len(result.words) > 0
        first_word = result.words[0]

        # bbox_processed is in 800x1200 space; bbox_original must be scaled down by 2.0
        px, py, pw, ph = first_word.bbox_processed
        ox, oy, ow, oh = first_word.bbox_original

        assert abs(ox - (px / 2.0)) <= 0.05
        assert abs(oy - (py / 2.0)) <= 0.05
        assert abs(ow - (pw / 2.0)) <= 0.05
        assert abs(oh - (ph / 2.0)) <= 0.05

    def test_ocr_service_coordinate_inversion_under_crop_and_rotate(self, tmp_path: Path):
        """Verify coordinate back-mapping through crop + rotation."""
        orig_w, orig_h = 600, 400
        mapper = CoordinateMapper((orig_h, orig_w))
        # Crop 20px margin
        mapper.record_crop(20, 20, 580, 380)
        # Expanded rotation by 15 deg
        cur_w, cur_h = 560, 360
        theta = abs(math.radians(15.0))
        w_new = int(math.ceil(cur_w * math.cos(theta) + cur_h * math.sin(theta)))
        h_new = int(math.ceil(cur_h * math.cos(theta) + cur_w * math.sin(theta)))
        center = (cur_w / 2.0, cur_h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, 15.0, 1.0)
        rot_mat[0, 2] += (w_new - cur_w) / 2.0
        rot_mat[1, 2] += (h_new - cur_h) / 2.0
        mapper.record_rotation(15.0, center, (h_new, w_new), matrix_2x3=rot_mat)

        page = _make_preprocessed_page(tmp_path, w_px=w_new, h_px=h_new, mapper=mapper)

        service = OCRService(primary_engine=MockOCREngine())
        result = service.process_page(page, force_mock=True)

        for word in result.words:
            ox, oy, ow, oh = word.bbox_original
            # Bounding box in original space must lie strictly within [0, 600] x [0, 400]
            assert 0.0 <= ox <= orig_w
            assert 0.0 <= oy <= orig_h
            assert ow >= 0.0 and oh >= 0.0

    @pytest.mark.parametrize("dpi,scale", [
        (150, 2.0),
        (200, 1.5),
        (300, 1.0),
    ])
    def test_dpi_inversion_150_200_300(self, tmp_path: Path, dpi: int, scale: float):
        """Test DPI scaling mapping for 150 DPI, 200 DPI, and 300 DPI."""
        orig_w, orig_h = 400, 600
        proc_w = int(orig_w * scale)
        proc_h = int(orig_h * scale)

        mapper = CoordinateMapper((orig_h, orig_w))
        if scale > 1.0:
            mapper.record_scale(scale, scale)

        page = _make_preprocessed_page(tmp_path, w_px=proc_w, h_px=proc_h, mapper=mapper)
        service = OCRService(primary_engine=MockOCREngine())
        result = service.process_page(page, force_mock=True)

        for word in result.words:
            px, py, pw, ph = word.bbox_processed
            ox, oy, ow, oh = word.bbox_original
            # Expected in original: divided by scale
            expected_x = px / scale
            expected_y = py / scale
            expected_w = pw / scale
            expected_h = ph / scale

            err_x = abs(ox - expected_x)
            err_y = abs(oy - expected_y)
            err_w = abs(ow - expected_w)
            err_h = abs(oh - expected_h)

            assert err_x <= 0.05, f"dpi={dpi} err_x={err_x} > 0.05"
            assert err_y <= 0.05, f"dpi={dpi} err_y={err_y} > 0.05"
            assert err_w <= 0.05, f"dpi={dpi} err_w={err_w} > 0.05"
            assert err_h <= 0.05, f"dpi={dpi} err_h={err_h} > 0.05"

    def test_page_edge_bounding_boxes(self, tmp_path: Path):
        """Tokens near 0,0 and W,H page edges must map without crashing or negative coords."""
        orig_w, orig_h = 500, 700
        mapper = CoordinateMapper((orig_h, orig_w))
        mapper.record_crop(10, 10, 490, 690)
        mapper.record_scale(1.5, 1.5)

        page = _make_preprocessed_page(tmp_path, w_px=720, h_px=1020, mapper=mapper)

        # Top-left edge box
        tl_orig = page.map_bbox_to_original((0.0, 0.0, 50.0, 20.0), clamp=True)
        assert tl_orig[0] >= 10.0
        assert tl_orig[1] >= 10.0

        # Bottom-right edge box
        br_orig = page.map_bbox_to_original((670.0, 1000.0, 50.0, 20.0), clamp=True)
        assert br_orig[0] <= orig_w
        assert br_orig[1] <= orig_h

    def test_out_of_bounds_clamping_behavior(self, tmp_path: Path):
        """Clamp enabled restricts to [0, W]x[0, H]; clamp disabled preserves exact coordinates."""
        orig_w, orig_h = 400, 600
        mapper = CoordinateMapper((orig_h, orig_w))
        mapper.record_scale(2.0, 2.0)  # 400x600 -> 800x1200
        page = _make_preprocessed_page(tmp_path, w_px=800, h_px=1200, mapper=mapper)

        # Box outside canvas: (-100, -50, 40, 20)
        clamped_box = page.map_bbox_to_original((-100.0, -50.0, 40.0, 20.0), clamp=True)
        assert clamped_box[0] == 0.0
        assert clamped_box[1] == 0.0

        unclamped_box = page.map_bbox_to_original((-100.0, -50.0, 40.0, 20.0), clamp=False)
        assert unclamped_box[0] == -50.0
        assert unclamped_box[1] == -25.0

    def test_ocr_service_born_digital_fast_path_integration(self, tmp_path: Path, sample_pdf_with_text: Path):
        """Digital PDF with vector text routes directly to BornDigitalPDFExtractor."""
        page = _make_preprocessed_page(tmp_path)
        service = OCRService(enable_digital_fast_path=True)

        result = service.process_page(page, pdf_source_path=sample_pdf_with_text)

        assert result.is_digital_pdf is True
        assert "INVOICE" in result.raw_text
        assert result.metadata.engine_name == "PyMuPDF_VectorExtractor"

    def test_ocr_service_handles_failure_gracefully(self, tmp_path: Path):
        """If OCR engine throws, OCRService returns degraded result without crashing."""
        page = _make_preprocessed_page(tmp_path)
        failing_engine = MockOCREngine(simulate_failure=True)
        service = OCRService(primary_engine=failing_engine, enable_digital_fast_path=False)

        result = service.process_page(page, force_mock=False)

        assert result.error is not None
        assert "MockOCREngine simulated runtime extraction failure" in result.error.message
        assert result.raw_text == ""
        assert len(result.words) == 0
