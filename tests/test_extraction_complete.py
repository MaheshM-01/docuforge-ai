"""
Universal AI Document Intelligence Platform — Phase 5C Extraction Test Suite
Comprehensive unit and integration test suite covering:
  - Lattice and borderless table extraction
  - Comb-box character-cell segmentation
  - OMR checkbox, radio button and density detection
  - Visual evidence cropping (colored stamps, signature anchors, photo proposals)
  - VLM adapter in disabled and mock modes
  - Coordinate back-mapping to pristine original documents
  - MasterExtractionService orchestration and error resilience
"""

import math
import json
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

import cv2
import numpy as np
import pytest

from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.models import (
    PreprocessedDocumentPage,
    PreprocessingProfile,
    ImageQualityMetrics,
)
from ocr.models import (
    OCRPageResult,
    OCRWord,
    OCRLine,
    OCRBlock,
    ConfidenceStatus,
    ExtractionMethod,
    OCRProcessingMetadata,
    OrientationResolutionResult,
    OrientationHypothesis,
)
from extraction.models import (
    CheckboxState,
    CheckboxShape,
    EvidenceType,
    VLMProvider,
    TableCell,
    ExtractedTable,
    CombCell,
    ExtractedCombField,
    ExtractedCheckbox,
    VisualEvidenceItem,
    VLMStructuredResponse,
    StructuredPageExtractionResult,
)
from extraction.table_extractor import TableExtractor
from extraction.comb_segmenter import CombSegmenter
from extraction.omr_detector import OMRDetector
from extraction.visual_cropper import VisualCropper
from extraction.vlm_engine import VLMEngineAdapter
from ocr.extraction_service import MasterExtractionService


# ---------------------------------------------------------------------------
# Helpers & Synthetic Fixture Generators
# ---------------------------------------------------------------------------

def _dummy_quality() -> ImageQualityMetrics:
    return ImageQualityMetrics(
        laplacian_variance=300.0,
        tenengrad_sharpness=6000.0,
        rms_contrast=65.0,
        local_contrast=60.0,
        mean_brightness=230.0,
        shadow_clipping_pct=0.2,
        highlight_clipping_pct=1.5,
        noise_estimate=2.0,
        text_visibility_score=50.0,
        edge_density=0.05,
        estimated_dpi=300,
        border_noise_ratio=0.01,
        composite_score=90.0,
        detected_defects=[],
    )


def _make_page_fixture(
    tmp_path: Path,
    image: np.ndarray,
    mapper: Optional[CoordinateMapper] = None,
) -> PreprocessedDocumentPage:
    h, w = image.shape[:2]
    orig_path = tmp_path / "orig.png"
    proc_path = tmp_path / "proc.png"
    cv2.imwrite(str(orig_path), image)
    cv2.imwrite(str(proc_path), image)

    qm = _dummy_quality()
    page = PreprocessedDocumentPage(
        page_number=1,
        original_image_path=orig_path,
        processed_image_path=proc_path,
        initial_quality=qm,
        final_quality=qm,
        applied_profile=PreprocessingProfile.BALANCED_PRINTED,
        estimated_orientation=0,
        orientation_confidence=0.90,
        orientation_source="ocr_resolver",
        orientation_requires_ocr_verification=False,
    )
    if mapper is None:
        mapper = CoordinateMapper(image.shape[:2])
    page.attach_coordinate_mapper(mapper)
    return page


def _draw_synthetic_lattice_table(
    img: np.ndarray,
    top_left: Tuple[int, int],
    cell_w: int = 120,
    cell_h: int = 40,
    rows: int = 3,
    cols: int = 3,
) -> Tuple[int, int, int, int]:
    """Draw clean black grid lines on image and return (x, y, w, h) bounding box."""
    x0, y0 = top_left
    total_w = cell_w * cols
    total_h = cell_h * rows

    # Outer border
    cv2.rectangle(img, (x0, y0), (x0 + total_w, y0 + total_h), (0, 0, 0), 2)
    # Horizontal dividers
    for r in range(1, rows):
        y = y0 + r * cell_h
        cv2.line(img, (x0, y), (x0 + total_w, y), (0, 0, 0), 2)
    # Vertical dividers
    for c in range(1, cols):
        x = x0 + c * cell_w
        cv2.line(img, (x, y0), (x, y0 + total_h), (0, 0, 0), 2)

    return (x0, y0, total_w, total_h)


def _draw_synthetic_comb_field(
    img: np.ndarray,
    top_left: Tuple[int, int],
    cell_w: int = 35,
    cell_h: int = 45,
    num_cells: int = 10,
) -> Tuple[int, int, int, int]:
    """Draw a 10-box numeric comb field (like PAN card)."""
    x0, y0 = top_left
    total_w = cell_w * num_cells
    cv2.rectangle(img, (x0, y0), (x0 + total_w, y0 + cell_h), (0, 0, 0), 2)
    for c in range(1, num_cells):
        x = x0 + c * cell_w
        cv2.line(img, (x, y0), (x, y0 + cell_h), (0, 0, 0), 2)
    return (x0, y0, total_w, cell_h)


# ===========================================================================
# 1. Table Extraction Tests (Lattice & Borderless)
# ===========================================================================

class TestTableExtraction:
    """Tests for lattice and borderless table extraction."""

    def test_lattice_table_detection_and_cells(self, tmp_path: Path):
        """Detect a 3x3 lattice table and associate words with cell coordinates."""
        h, w = 800, 1000
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        tbl_box = _draw_synthetic_lattice_table(canvas, (100, 150), cell_w=150, cell_h=50, rows=3, cols=3)

        # Create mock OCR words placed inside cells
        words = []
        labels = ["Item", "Qty", "Price", "Widget A", "2", "500", "Widget B", "5", "1250"]
        idx = 0
        for r in range(3):
            for c in range(3):
                cx = 100 + c * 150 + 20
                cy = 150 + r * 50 + 25
                word_obj = OCRWord(
                    text=labels[idx],
                    confidence=0.98,
                    bbox_processed=(float(cx), float(cy), 40.0, 15.0),
                    bbox_original=(float(cx), float(cy), 40.0, 15.0),
                )
                words.append(word_obj)
                idx += 1

        ocr_res = OCRPageResult(
            page_number=1,
            words=words,
            lines=[],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        page = _make_page_fixture(tmp_path, canvas)
        extractor = TableExtractor()
        tables = extractor.extract_tables(canvas, ocr_res, page)

        assert len(tables) >= 1
        tbl = tables[0]
        assert tbl.is_lattice is True
        assert tbl.num_rows == 3
        assert tbl.num_cols == 3
        assert len(tbl.cells) == 9

        # Check header row
        headers = [c.text for c in tbl.cells if c.row_idx == 0]
        assert "Item" in headers[0]
        assert "Qty" in headers[1]
        assert "Price" in headers[2]

        # Verify DataFrame dict
        assert "Item" in tbl.dataframe_dict or "col_0" in tbl.dataframe_dict

    def test_borderless_table_reconstruction(self, tmp_path: Path):
        """Detect borderless table from vertically aligned multi-column text lines."""
        canvas = np.full((600, 800, 3), 255, dtype=np.uint8)

        # Create 3 lines of 3 aligned columns
        lines = []
        all_words = []
        data = [
            [("Description", 100), ("Quantity", 300), ("Amount", 500)],
            [("Consulting", 100), ("10", 300), ("15000", 500)],
            [("Development", 100), ("20", 300), ("30000", 500)],
            [("Maintenance", 100), ("5", 300), ("7500", 500)],
        ]

        for r_i, row in enumerate(data):
            row_words = []
            y = 150 + r_i * 40
            for text, x in row:
                w_obj = OCRWord(
                    text=text,
                    confidence=0.95,
                    bbox_processed=(float(x), float(y), 80.0, 20.0),
                    bbox_original=(float(x), float(y), 80.0, 20.0),
                )
                row_words.append(w_obj)
                all_words.append(w_obj)

            line_obj = OCRLine(
                line_number=r_i + 1,
                text=" ".join(t[0] for t in row),
                confidence=0.95,
                words=row_words,
                bbox_processed=(100.0, float(y), 500.0, 25.0),
                bbox_original=(100.0, float(y), 500.0, 25.0),
            )
            lines.append(line_obj)

        ocr_res = OCRPageResult(
            page_number=1,
            words=all_words,
            lines=lines,
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        page = _make_page_fixture(tmp_path, canvas)
        extractor = TableExtractor()
        tables = extractor.extract_tables(canvas, ocr_res, page)

        assert len(tables) >= 1
        tbl = tables[0]
        assert tbl.is_lattice is False
        assert tbl.num_rows == 4
        assert tbl.num_cols == 3
        # Check text in cell (0, 0)
        c00 = next(c for c in tbl.cells if c.row_idx == 0 and c.col_idx == 0)
        assert c00.text == "Description"

    def test_empty_page_no_tables(self, tmp_path: Path):
        """Page with no grid lines and no tabular lines returns empty list."""
        canvas = np.full((400, 500, 3), 255, dtype=np.uint8)
        ocr_res = OCRPageResult(
            page_number=1,
            words=[],
            lines=[],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )
        page = _make_page_fixture(tmp_path, canvas)
        extractor = TableExtractor()
        tables = extractor.extract_tables(canvas, ocr_res, page)
        assert tables == []


# ===========================================================================
# 2. Comb-Box Character Segmentation Tests
# ===========================================================================

class TestCombSegmentation:
    """Tests for character-cell comb box detection and segmentation."""

    def test_10_cell_comb_segmentation(self, tmp_path: Path):
        """Segment a 10-box PAN field into 10 distinct character cells."""
        canvas = np.full((400, 600, 3), 255, dtype=np.uint8)
        box = _draw_synthetic_comb_field(canvas, (100, 150), cell_w=35, cell_h=45, num_cells=10)

        # Draw ink in 8 cells, leave 2 empty
        for i in range(8):
            cx = 100 + i * 35 + 10
            cy = 150 + 25
            cv2.putText(canvas, str(i), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        page = _make_page_fixture(tmp_path, canvas)
        segmenter = CombSegmenter(evidence_storage_dir=tmp_path / "crops")
        combs = segmenter.detect_and_segment_combs(canvas, page, save_character_crops=True)

        assert len(combs) >= 1
        comb = combs[0]
        assert comb.cell_count == 10
        assert len(comb.cells) == 10

        # Verify left-to-right ordering
        for i in range(len(comb.cells) - 1):
            assert comb.cells[i].bbox_processed[0] < comb.cells[i + 1].bbox_processed[0]

        # Verify empty cell detection on the last 2 cells
        assert comb.cells[-1].is_empty is True
        assert comb.cells[0].is_empty is False

    def test_empty_cells_detected_without_character_fabrication(self, tmp_path: Path):
        """Segmenter must never fabricate recognized characters."""
        canvas = np.full((300, 500, 3), 255, dtype=np.uint8)
        _draw_synthetic_comb_field(canvas, (50, 100), cell_w=30, cell_h=40, num_cells=6)

        page = _make_page_fixture(tmp_path, canvas)
        segmenter = CombSegmenter()
        combs = segmenter.detect_and_segment_combs(canvas, page)

        assert len(combs) >= 1
        comb = combs[0]
        for cell in comb.cells:
            # character string must remain None (never fabricated)
            assert cell.character is None
            assert cell.is_empty is True


# ===========================================================================
# 3. OMR Checkbox & Radio Detection Tests
# ===========================================================================

class TestOMRDetector:
    """Tests for square checkboxes, circular options, mark density and label association."""

    def test_checked_unchecked_and_ambiguous_boxes(self, tmp_path: Path):
        """Detect checked, unchecked, and ambiguous checkboxes with correct states."""
        canvas = np.full((400, 600, 3), 255, dtype=np.uint8)

        # 1. Unchecked Box at (100, 100)
        cv2.rectangle(canvas, (100, 100), (130, 130), (0, 0, 0), 2)

        # 2. Checked Box at (100, 160) - filled with solid cross
        cv2.rectangle(canvas, (100, 160), (130, 190), (0, 0, 0), 2)
        cv2.line(canvas, (105, 165), (125, 185), (0, 0, 0), 3)
        cv2.line(canvas, (105, 185), (125, 165), (0, 0, 0), 3)

        # 3. Ambiguous Box at (100, 220) - faint dot inside
        cv2.rectangle(canvas, (100, 220), (130, 250), (0, 0, 0), 2)
        cv2.circle(canvas, (115, 235), 3, (0, 0, 0), -1)

        # OCR words nearby
        words = [
            OCRWord(text="Prepaid", confidence=0.95, bbox_processed=(140.0, 105.0, 60.0, 20.0), bbox_original=(140.0, 105.0, 60.0, 20.0)),
            OCRWord(text="Postpaid", confidence=0.95, bbox_processed=(140.0, 165.0, 65.0, 20.0), bbox_original=(140.0, 165.0, 65.0, 20.0)),
            OCRWord(text="Roaming", confidence=0.95, bbox_processed=(140.0, 225.0, 65.0, 20.0), bbox_original=(140.0, 225.0, 65.0, 20.0)),
        ]
        ocr_res = OCRPageResult(
            page_number=1,
            words=words,
            lines=[],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        page = _make_page_fixture(tmp_path, canvas)
        detector = OMRDetector(checked_threshold=0.18, unchecked_threshold=0.04)
        cbs = detector.detect_checkboxes(canvas, ocr_res, page)

        assert len(cbs) == 3
        # Sort by y
        cbs.sort(key=lambda c: c.bbox_processed[1])

        # 1. Unchecked
        assert cbs[0].state == CheckboxState.UNCHECKED
        assert cbs[0].nearby_label == "Prepaid"

        # 2. Checked
        assert cbs[1].state == CheckboxState.CHECKED
        assert cbs[1].nearby_label == "Postpaid"
        assert cbs[1].fill_density > 0.15

        # 3. Ambiguous
        assert cbs[2].state == CheckboxState.AMBIGUOUS
        assert cbs[2].nearby_label == "Roaming"

    def test_circular_radio_button_detection(self, tmp_path: Path):
        """Detect circular radio-button option."""
        canvas = np.full((300, 400, 3), 255, dtype=np.uint8)
        # Circular radio at (100, 100) with radius 12
        cv2.circle(canvas, (100, 100), 12, (0, 0, 0), 2)

        page = _make_page_fixture(tmp_path, canvas)
        detector = OMRDetector()
        cbs = detector.detect_checkboxes(canvas, None, page)

        assert len(cbs) == 1
        assert cbs[0].shape == CheckboxShape.CIRCULAR
        assert cbs[0].state == CheckboxState.UNCHECKED


# ===========================================================================
# 4. Visual Evidence Cropping (Stamps, Signatures, Photos)
# ===========================================================================

class TestVisualEvidenceCropper:
    """Tests for colored stamp detection, signature proposals, and photo proposals."""

    def test_colored_stamps_detected_in_blue_and_red(self, tmp_path: Path):
        """Detect blue and red rubber stamps via HSV color masking."""
        canvas = np.full((600, 800, 3), 255, dtype=np.uint8)

        # Draw blue circular stamp at (150, 150)
        # BGR for blue ink: (200, 50, 20) -> Hue ~108 in HSV
        cv2.circle(canvas, (200, 200), 45, (200, 50, 20), 4)
        cv2.putText(canvas, "VERIFIED", (160, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 50, 20), 2)

        # Draw red oval stamp at (450, 200)
        # BGR for red ink: (30, 30, 210) -> Hue ~0 in HSV
        cv2.ellipse(canvas, (450, 200), (60, 35), 0, 0, 360, (30, 30, 210), 4)
        cv2.putText(canvas, "REJECTED", (415, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 210), 2)

        page = _make_page_fixture(tmp_path, canvas)
        cropper = VisualCropper(output_storage_dir=tmp_path / "evidence")
        evidence = cropper.extract_visual_evidence(canvas, None, page, save_crops=True)

        stamps = [e for e in evidence if e.evidence_type == EvidenceType.STAMP]
        assert len(stamps) >= 2

        color_families = [s.color_family for s in stamps]
        assert "blue" in color_families
        assert "red" in color_families

        # Check crops exist on disk
        for s in stamps:
            assert s.crop_path is not None
            assert s.crop_path.exists()
            assert s.is_candidate_proposal is True

    def test_solid_color_block_rejected_as_non_stamp(self, tmp_path: Path):
        """Solid computer-generated rectangular color blocks must be rejected as non-stamps."""
        canvas = np.full((400, 500, 3), 255, dtype=np.uint8)
        # Solid blue banner filling entire top (ink density = 100%)
        canvas[20:80, 50:450] = (220, 50, 20)

        page = _make_page_fixture(tmp_path, canvas)
        cropper = VisualCropper()
        evidence = cropper.extract_visual_evidence(canvas, None, page)

        stamps = [e for e in evidence if e.evidence_type == EvidenceType.STAMP]
        assert len(stamps) == 0

    def test_signature_candidate_proposal(self, tmp_path: Path):
        """Propose signature candidate region near 'Signature of Subscriber' text anchor."""
        canvas = np.full((500, 600, 3), 255, dtype=np.uint8)

        # Draw handwritten-like signature strokes at y=250..280
        pts = np.array([[200, 260], [230, 245], [260, 275], [290, 240], [330, 270]], np.int32)
        cv2.polylines(canvas, [pts], False, (0, 0, 0), 2)

        # OCR anchor at y=300: "Signature of Subscriber"
        word_obj = OCRWord(
            text="Signature",
            confidence=0.98,
            bbox_processed=(200.0, 300.0, 100.0, 25.0),
            bbox_original=(200.0, 300.0, 100.0, 25.0),
        )
        ocr_res = OCRPageResult(
            page_number=1,
            words=[word_obj],
            lines=[],
            blocks=[],
            orientation=OrientationResolutionResult(resolved_angle=0),
            metadata=OCRProcessingMetadata(engine_name="Test", extraction_method=ExtractionMethod.MOCK_OCR, latency_ms=1.0),
        )

        page = _make_page_fixture(tmp_path, canvas)
        cropper = VisualCropper()
        evidence = cropper.extract_visual_evidence(canvas, ocr_res, page)

        sigs = [e for e in evidence if e.evidence_type == EvidenceType.SIGNATURE]
        assert len(sigs) >= 1
        assert sigs[0].is_candidate_proposal is True
        assert sigs[0].nearby_label == "Signature"


# ===========================================================================
# 5. Multimodal VLM Adapter Tests
# ===========================================================================

class TestVLMEngineAdapter:
    """Tests for optional VLM adapter in disabled, mock, and unavailable states."""

    def test_vlm_disabled_by_default(self):
        adapter = VLMEngineAdapter(provider=VLMProvider.DISABLED)
        assert adapter.is_available() is False
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        res = adapter.process_page(img, page_number=1)

        assert res.provider == VLMProvider.DISABLED
        assert "disabled by configuration" in res.error
        assert res.extracted_fields == {}

    def test_mock_vlm_provider_returns_structured_data(self):
        canned = {"invoice_total": "54000.00", "currency": "INR"}
        adapter = VLMEngineAdapter(provider=VLMProvider.MOCK, mock_canned_data=canned)
        assert adapter.is_available() is True

        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        res = adapter.process_page(img, page_number=1)

        assert res.provider == VLMProvider.MOCK
        assert res.is_mock is True
        assert res.extracted_fields == canned
        assert res.error is None


# ===========================================================================
# 6. Coordinate Invariance & Master Extraction Service Integration
# ===========================================================================

class TestMasterExtractionServiceIntegration:
    """Integration test verifying end-to-end extraction and coordinate mapping invariance."""

    def test_master_service_all_detectors_coordinate_invariance(self, tmp_path: Path):
        """Verify that tables, combs, and checkboxes map from 300 DPI back to original under 2x scale."""
        orig_w, orig_h = 500, 700
        proc_w, proc_h = 1000, 1400  # 2.0x upscale

        mapper = CoordinateMapper((orig_h, orig_w))
        mapper.record_scale(2.0, 2.0)

        canvas = np.full((proc_h, proc_w, 3), 255, dtype=np.uint8)
        # Draw table
        _draw_synthetic_lattice_table(canvas, (100, 100), cell_w=150, cell_h=40, rows=2, cols=2)
        # Draw comb box
        _draw_synthetic_comb_field(canvas, (100, 300), cell_w=30, cell_h=40, num_cells=6)
        # Draw checkbox
        cv2.rectangle(canvas, (100, 450), (130, 480), (0, 0, 0), 2)

        page = _make_page_fixture(tmp_path, canvas, mapper=mapper)

        service = MasterExtractionService(evidence_storage_dir=tmp_path / "evidence")
        result = service.extract_structured_page(
            preprocessed_page=page,
            enable_tables=True,
            enable_combs=True,
            enable_omr=True,
            enable_visual_evidence=True,
            enable_vlm=False,
        )

        assert result.page_number == 1
        assert len(result.tables) >= 1
        assert len(result.comb_fields) >= 1
        assert len(result.checkboxes) >= 1

        # Check Table coordinate back-mapping
        tbl = result.tables[0]
        # In processed space, table starts at ~100; in original space, it must be ~50
        assert abs(tbl.bbox_original[0] - (tbl.bbox_processed[0] / 2.0)) <= 0.05
        assert abs(tbl.bbox_original[1] - (tbl.bbox_processed[1] / 2.0)) <= 0.05

        # Check Comb coordinate back-mapping
        comb = result.comb_fields[0]
        assert abs(comb.bbox_original[0] - (comb.bbox_processed[0] / 2.0)) <= 0.05

        # Check Checkbox coordinate back-mapping
        cb = result.checkboxes[0]
        assert abs(cb.bbox_original[0] - (cb.bbox_processed[0] / 2.0)) <= 0.05

    def test_individual_detector_failure_resilience(self, tmp_path: Path):
        """A failure in table extraction must not crash comb, OMR or OCR detectors."""
        canvas = np.full((400, 600, 3), 255, dtype=np.uint8)
        page = _make_page_fixture(tmp_path, canvas)

        class FailingTableExtractor(TableExtractor):
            def extract_tables(self, *args, **kwargs):
                raise RuntimeError("Simulated table extractor hardware crash")

        service = MasterExtractionService(table_extractor=FailingTableExtractor())
        result = service.extract_structured_page(page, enable_tables=True, enable_omr=True)

        assert "tables" in result.detector_errors
        assert "Simulated table extractor hardware crash" in result.detector_errors["tables"]
        # Other detectors completed safely without crashing the batch
        assert result.tables == []

    def test_structured_page_result_json_serialization(self, tmp_path: Path):
        """Verify full StructuredPageExtractionResult serializes cleanly to JSON."""
        canvas = np.full((200, 300, 3), 255, dtype=np.uint8)
        page = _make_page_fixture(tmp_path, canvas)
        service = MasterExtractionService()
        result = service.extract_structured_page(page)

        json_str = result.model_dump_json()
        assert "page_number" in json_str
        parsed = json.loads(json_str)
        assert parsed["page_number"] == 1
