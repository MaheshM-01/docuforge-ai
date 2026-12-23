"""
DocuForge AI — Stage 2A Physical-DPI Normalization Tests
======================================================
Validates DPI-normalized morphology, bounds, and search geometry across:
  - Native 1:1 PDF rasters (72 effective DPI)
  - Legacy PDF rendering (200 DPI)
  - Image & alternate DPI inputs (150 DPI, 300 DPI)
  - Strict source-image preservation (zero full-page resizing) and default backwards compatibility.
"""

from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
import pytest

from app.models.document import BoundingBox, OCRLine
from extraction.comb_segmenter import CombSegmenter
from extraction.universal_extractor import UniversalDocumentExtractor
from handwriting.classifier import TextTypeClassifier
from handwriting.htr_engine import HandwritingRecognitionEngine
from handwriting.models import TextZoneType
from handwriting.signature_detector import SignatureDetector
from ocr.models import (
    EngineStatus,
    ExtractionMethod,
    OCRPageResult,
    OCRProcessingMetadata,
    OrientationResolutionResult,
)


def _draw_physical_comb_page(dpi: float, num_cells: int = 8) -> tuple[np.ndarray, int, int]:
    """
    Create a synthetic comb-box form page scaled proportionally to `dpi`
    (physical box: 0.20 in tall, 0.25 in per cell, 0.5 in top-left margin).
    """
    scale = dpi / 300.0
    page_w = max(220, int(round(1200 * scale)))
    page_h = max(160, int(round(800 * scale)))
    x0 = max(20, int(round(150 * scale)))
    y0 = max(20, int(round(150 * scale)))
    cell_w = max(14, int(round(75 * scale)))
    box_h = max(14, int(round(60 * scale)))
    thick = max(1, int(round(3 * scale)))

    img = np.full((page_h, page_w, 3), 255, dtype=np.uint8)
    for i in range(num_cells):
        cx = x0 + i * cell_w
        cv2.rectangle(img, (cx, y0), (cx + cell_w, y0 + box_h), (25, 25, 25), thick)
    return img, box_h, cell_w


@pytest.mark.parametrize("dpi", [72.0, 150.0, 200.0, 300.0])
def test_comb_segmenter_scales_across_effective_dpis_without_resizing(tmp_path, dpi):
    """CombSegmenter must segment physical comb boxes across 72/150/200/300 DPI in native pixel coords."""
    img, exp_h, exp_w = _draw_physical_comb_page(dpi=dpi, num_cells=8)
    snapshot = img.copy()

    seg = CombSegmenter(min_cells=3, max_cells=24, evidence_storage_dir=tmp_path)
    fields = seg.detect_and_segment_combs(img, effective_dpi=dpi)

    # Source image must remain untouched in place
    assert np.array_equal(img, snapshot)
    assert len(fields) >= 1
    cf = fields[0]
    assert 7 <= cf.cell_count <= 9
    bx, by, bw, bh = cf.bbox_processed
    assert bh >= exp_h * 0.85 and bh <= exp_h * 2.2
    assert cf.cells[0].bbox_processed[2] >= exp_w * 0.7


def test_comb_segmenter_preserves_legacy_300dpi_default(tmp_path):
    """Calling CombSegmenter without effective_dpi preserves exact 300-DPI baseline behavior."""
    img, _, _ = _draw_physical_comb_page(dpi=300.0, num_cells=6)
    seg = CombSegmenter(min_cells=3, max_cells=24, evidence_storage_dir=tmp_path)
    fields_default = seg.detect_and_segment_combs(img)
    fields_explicit = seg.detect_and_segment_combs(img, effective_dpi=300.0)
    assert len(fields_default) == len(fields_explicit) >= 1
    assert fields_default[0].cell_count == fields_explicit[0].cell_count
    assert fields_default[0].bbox_processed == fields_explicit[0].bbox_processed


@pytest.mark.parametrize("dpi", [72.0, 150.0, 200.0, 300.0])
def test_signature_detector_normalizes_search_window_and_crop_bounds(tmp_path, dpi):
    """Signature search window & printed-text metrics must scale cleanly across 72/150/200/300 DPI."""
    scale = dpi / 200.0
    img_w = max(320, int(round(1000 * scale)))
    img_h = max(240, int(round(800 * scale)))
    img = np.full((img_h, img_w, 3), 255, dtype=np.uint8)

    ay1 = int(round(500 * scale))
    ay2 = int(round(528 * scale))
    ax1 = int(round(200 * scale))
    ax2 = int(round(460 * scale))

    # Draw organic signature ~0.25 in above anchor (scaled cleanly with DPI)
    sig_pts = np.array(
        [
            [ax1 + int(round(20 * scale)), ay1 - int(round(20 * scale))],
            [ax1 + int(round(70 * scale)), ay1 - int(round(55 * scale))],
            [ax1 + int(round(120 * scale)), ay1 - int(round(18 * scale))],
            [ax1 + int(round(180 * scale)), ay1 - int(round(62 * scale))],
            [ax1 + int(round(230 * scale)), ay1 - int(round(25 * scale))],
        ],
        dtype=np.int32,
    )
    cv2.polylines(img, [sig_pts.reshape((-1, 1, 2))], False, (140, 40, 20), max(1, int(round(3 * scale))), cv2.LINE_AA)

    det = SignatureDetector(evidence_dir=tmp_path)
    res = det.detect_signature_near_anchor(
        img,
        anchor_bbox={"x1": ax1, "y1": ay1, "x2": ax2, "y2": ay2},
        label_text="Signature of Applicant",
        search_region="above",
        effective_dpi=dpi,
    )

    assert res.detected is True
    assert res.confidence >= 0.70
    # Returned bbox must stay strictly in the original image's coordinate space
    assert 0 <= res.bbox["x1"] < res.bbox["x2"] <= img_w
    assert 0 <= res.bbox["y1"] < res.bbox["y2"] <= img_h
    assert res.bbox["y2"] == float(ay1)
    # Crop saved at native coordinates without resizing
    crop_disk = cv2.imread(res.crop_path)
    assert crop_disk is not None
    assert crop_disk.shape[:2] == (int(res.bbox["y2"] - res.bbox["y1"]), int(res.bbox["x2"] - res.bbox["x1"]))


def test_signature_detector_72dpi_printed_paragraph_still_rejected(tmp_path):
    """At 72 effective DPI, multi-line printed form clauses above an anchor must still be rejected."""
    det = SignatureDetector(evidence_dir=tmp_path)
    # 72 DPI printed clause (~10-12px font height across 3 lines inside search box)
    crop_72 = np.full((34, 220, 3), 255, dtype=np.uint8)
    for row_y in (10, 20, 30):
        cv2.putText(crop_72, "I hereby declare details correct", (6, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (20, 20, 20), 1)
    res = det.detect_in_crop(crop_72, nearby_label="Declaration", effective_dpi=72.0)
    assert res.detected is False
    assert res.rejection_reason in ("machine_printed_text_block", "machine_printed_form_clause")


def test_classifier_and_htr_accept_small_72dpi_crops_and_preserve_legacy_200dpi():
    """Verify 72 DPI small handwritten strip works while 200 DPI / default remains unchanged."""
    cls = TextTypeClassifier()

    # Small handwritten line at 72 DPI (6px height would fail legacy h < 8 guard without DPI normalization)
    small_hw = np.full((6, 36, 3), 255, dtype=np.uint8)
    cv2.line(small_hw, (2, 4), (10, 1), (10, 10, 10), 1)
    cv2.line(small_hw, (10, 1), (20, 5), (10, 10, 10), 2)
    cv2.line(small_hw, (20, 5), (32, 2), (10, 10, 10), 1)
    zt_nat, _, _ = cls.classify_crop(small_hw, effective_dpi=72.0)
    zt_legacy, _, _ = cls.classify_crop(small_hw)  # default 200 DPI baseline rejects h < 8
    assert zt_legacy == TextZoneType.UNKNOWN
    assert zt_nat != TextZoneType.UNKNOWN

    # Legacy 200 DPI printed vs handwritten crops remain invariant
    printed_200 = np.full((40, 180, 3), 255, dtype=np.uint8)
    cv2.putText(printed_200, "DOCUFORGE AI", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    assert cls.classify_crop(printed_200)[0] == cls.classify_crop(printed_200, effective_dpi=200.0)[0] == TextZoneType.PRINTED


def test_universal_extractor_forwards_effective_dpi_for_native_and_rendered_paths(monkeypatch):
    """UniversalDocumentExtractor passes 72.0 DPI for native 1:1 PDFs and 200.0 DPI for fallback PDFs."""
    extractor = UniversalDocumentExtractor()
    recorded_calls = []

    def _spy_ocr(img, page_number=1, language="en"):
        return OCRPageResult(
            page_number=page_number,
            raw_text="Customer Name: TEST",
            lines=[],
            low_confidence_lines=[],
            mean_confidence=0.90,
            orientation=OrientationResolutionResult(resolved_angle=0, confidence=0.99),
            metadata=OCRProcessingMetadata(
                engine_name="RapidOCR",
                extraction_method=ExtractionMethod.RAPIDOCR,
                engine_status=EngineStatus.REAL_OCR,
                latency_ms=1.0,
            ),
        )

    def _spy_htr(page_img_bgr, ocr_lines, page_num=1, save_crops=True, effective_dpi=None):
        recorded_calls.append((page_img_bgr.shape[:2], effective_dpi))
        return {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}, "telemetry": None}

    monkeypatch.setattr(extractor.ocr_engine, "extract_text", _spy_ocr)
    monkeypatch.setattr(extractor.htr_engine, "analyze_page_handwriting", _spy_htr)
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    # 1) Native 1:1 PDF -> effective_dpi=72.0, unresized (600, 400)
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    ok, enc = cv2.imencode(".png", img)
    assert ok
    d1 = fitz.open()
    p1 = d1.new_page(width=400.0, height=600.0)
    p1.insert_image(fitz.Rect(0, 0, 400.0, 600.0), stream=enc.tobytes())
    b1 = d1.tobytes()
    d1.close()

    extractor.process(b1, filename="native_scan.pdf")
    assert len(recorded_calls) == 1
    assert recorded_calls[0] == ((600, 400), 72.0)

    # 2) Vector PDF fallback -> effective_dpi=200.0
    recorded_calls.clear()
    d2 = fitz.open()
    p2 = d2.new_page(width=400.0, height=600.0)
    p2.insert_text((40, 80), "TAX INVOICE #100", fontsize=12)
    b2 = d2.tobytes()
    d2.close()

    extractor.process(b2, filename="vector.pdf")
    assert len(recorded_calls) == 1
    assert recorded_calls[0][1] == 200.0
