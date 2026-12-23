"""
DocuForge AI — Phase 3 Post-Extraction Remediation Regression Tests (Defects A–G)
"""

import io
from pathlib import Path
from unittest.mock import patch
import cv2
import fitz
import numpy as np
import pytest

from ocr.rapid_engine import RapidOCREngine
from ocr.models import OCRPageResult
from app.models.document import OCRLine as DocOCRLine, BoundingBox
from extraction.universal_extractor import UniversalDocumentExtractor


def _make_synthetic_pdf_with_embedded_scan(width_px: int = 1660, height_px: int = 2400) -> bytes:
    """Create a 1-page PDF embedding a full-page raster image at 72 PDF pt/in."""
    img = np.full((height_px, width_px, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Bharti Airtel Limited", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    cv2.putText(img, "Customer Name: TEST USER", (120, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    ok, enc = cv2.imencode(".png", img)
    assert ok
    img_bytes = enc.tobytes()

    doc = fitz.open()
    page = doc.new_page(width=float(width_px), height=float(height_px))
    page.insert_image(fitz.Rect(0, 0, float(width_px), float(height_px)), stream=img_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class _FakeRawRapidOCR:
    """Fake callable matching rapidocr_onnxruntime.RapidOCR return contract."""

    def __init__(self, items):
        self._items = items
        self.text_cls = None

    def __call__(self, image):
        return self._items, [0.01, 0.01, 0.01]


def test_phase3a_low_confidence_detections_retained_in_telemetry(monkeypatch):
    """Test #8: Sub-threshold detections (< 0.5) are retained in low_confidence_lines without polluting lines."""
    engine = RapidOCREngine()
    fake_items = [
        ([[10, 10], [120, 10], [120, 35], [10, 35]], "Valid Line", 0.88),
        ([[200, 10], [225, 10], [225, 35], [200, 35]], "M", 0.4228),
        ([[300, 10], [420, 10], [420, 35], [300, 35]], "tyaes/Male", 0.4862),
    ]
    monkeypatch.setattr(engine, "_is_available", True)
    monkeypatch.setattr(engine, "_get_engine", lambda: _FakeRawRapidOCR(fake_items))
    monkeypatch.setattr(engine, "detect_orientation", lambda img: (0, 0.99))

    dummy_img = np.full((100, 500, 3), 255, dtype=np.uint8)
    result: OCRPageResult = engine.extract_text(dummy_img, page_number=1)

    assert [l.text for l in result.lines] == ["Valid Line"]
    assert len(result.low_confidence_lines) == 2
    low_texts = {l.text: l.confidence for l in result.low_confidence_lines}
    assert low_texts["M"] == pytest.approx(0.4228, abs=1e-4)
    assert low_texts["tyaes/Male"] == pytest.approx(0.4862, abs=1e-4)


def test_phase3a_pdf_rendering_does_not_downscale_below_native_scan(monkeypatch):
    """Test #9: OCR input dimensions must never shrink below embedded source scan dimensions."""
    pdf_bytes = _make_synthetic_pdf_with_embedded_scan(width_px=1660, height_px=2400)
    captured_shapes = []

    extractor = UniversalDocumentExtractor()

    def _spy_extract(img, page_number=1, language="en"):
        captured_shapes.append(img.shape[:2])
        from ocr.models import (
            OCRProcessingMetadata,
            OrientationResolutionResult,
            ExtractionMethod,
            EngineStatus,
        )
        return OCRPageResult(
            page_number=page_number,
            raw_text="Customer Name: TEST USER",
            lines=[],
            low_confidence_lines=[],
            mean_confidence=0.9,
            orientation=OrientationResolutionResult(resolved_angle=0, confidence=0.95),
            metadata=OCRProcessingMetadata(
                engine_name="RapidOCR",
                extraction_method=ExtractionMethod.RAPIDOCR,
                engine_status=EngineStatus.REAL_OCR,
                latency_ms=1.0,
            ),
        )

    monkeypatch.setattr(extractor.ocr_engine, "extract_text", _spy_extract)
    monkeypatch.setattr(extractor.htr_engine, "analyze_page_handwriting", lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}})
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    resp = extractor.process(file_bytes=pdf_bytes, filename="synthetic_scan.pdf")
    assert len(captured_shapes) == 1
    in_h, in_w = captured_shapes[0]
    assert in_h >= 2400
    assert in_w >= 1660
    assert resp["raw_ocr_telemetry"]["pages"][0]["native_image_max_dim_px"] == 2400
    assert resp["raw_ocr_telemetry"]["pages"][0]["ocr_input_dimensions_px"]["height"] >= 2400


def test_phase3a_telecom_caf_reuses_primary_ocr_without_second_scan(monkeypatch):
    """Phase 3A: When UniversalDocumentExtractor classifies airtel_caf, AirtelCAFParser reuses primary page_records."""
    pdf_bytes = _make_synthetic_pdf_with_embedded_scan(width_px=1600, height_px=2200)
    extractor = UniversalDocumentExtractor()

    ocr_call_count = {"n": 0}
    orig_extract = extractor.ocr_engine.extract_text

    def _counting_extract(img, page_number=1, language="en"):
        ocr_call_count["n"] += 1
        return orig_extract(img, page_number=page_number, language=language)

    monkeypatch.setattr(extractor.ocr_engine, "extract_text", _counting_extract)
    monkeypatch.setattr(extractor.htr_engine, "analyze_page_handwriting", lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}})
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    resp = extractor.process(file_bytes=pdf_bytes, filename="test_caf_sample.pdf")
    # 1 call for page 1 in primary Stage 3 ONLY (zero redundant full-page re-OCR in AirtelCAFParser)
    assert ocr_call_count["n"] == 1
    assert resp["document_type"] == "airtel_caf"


def test_phase3b_adjacent_house_corporate_pin_rejection_and_attached_pin(tmp_path):
    """Tests #1, #2, #3, #5: Section-isolated address/PIN, attached PIN, no '1-1' default, confidence-based father name."""
    from app.models.document import BoundingBox, OCRLine as DocOCRLine
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector

    # Minimal 2-page PDF so fitz.open works without OCR inference (we supply precomputed_page_records)
    doc = fitz.open()
    doc.new_page(width=1000, height=1400)
    doc.new_page(width=1000, height=1400)
    pdf_path = tmp_path / "synthetic_caf.pdf"
    doc.save(str(pdf_path))
    doc.close()

    p0_lines = [
        DocOCRLine(text="-Registeredaddress:BhartCrecent,NewDelhi-110070", confidence=0.80, page=1, bbox=BoundingBox(100, 80, 900, 110)),
        DocOCRLine(text="Customer's Name*", confidence=0.82, page=1, bbox=BoundingBox(60, 220, 260, 245)),
        DocOCRLine(text="ARJUN KUMAR RAO", confidence=0.91, page=1, bbox=BoundingBox(300, 220, 620, 248)),
        DocOCRLine(text="Father's/Mother's/", confidence=0.83, page=1, bbox=BoundingBox(60, 260, 260, 285)),
        DocOCRLine(text="Late Mohan Rao", confidence=0.92, page=1, bbox=BoundingBox(300, 258, 560, 288)),
        DocOCRLine(text="COMPLETE PRESENT/LOCAL ADDRESS", confidence=0.88, page=1, bbox=BoundingBox(60, 400, 600, 430)),
        DocOCRLine(text="House/Fiat Number", confidence=0.83, page=1, bbox=BoundingBox(60, 450, 260, 480)),
        DocOCRLine(text="12-4-88/A", confidence=0.89, page=1, bbox=BoundingBox(280, 448, 420, 480)),
        DocOCRLine(text="Street/Village Address", confidence=0.85, page=1, bbox=BoundingBox(500, 450, 700, 480)),
        DocOCRLine(text="Station Road", confidence=0.90, page=1, bbox=BoundingBox(720, 448, 880, 480)),
        DocOCRLine(text="Locality/Tehsil", confidence=0.85, page=1, bbox=BoundingBox(60, 500, 240, 530)),
        DocOCRLine(text="Madhapur", confidence=0.91, page=1, bbox=BoundingBox(280, 498, 420, 530)),
        DocOCRLine(text="City/District", confidence=0.85, page=1, bbox=BoundingBox(500, 500, 660, 530)),
        DocOCRLine(text="Hyderabad", confidence=0.92, page=1, bbox=BoundingBox(720, 498, 880, 530)),
        DocOCRLine(text="state/ut Telangana", confidence=0.88, page=1, bbox=BoundingBox(500, 550, 720, 580)),
        DocOCRLine(text="PIN", confidence=0.75, page=1, bbox=BoundingBox(740, 550, 780, 580)),
        DocOCRLine(text="5", confidence=0.82, page=1, bbox=BoundingBox(790, 550, 810, 580)),
        DocOCRLine(text="0", confidence=0.82, page=1, bbox=BoundingBox(815, 550, 835, 580)),
        DocOCRLine(text="0", confidence=0.82, page=1, bbox=BoundingBox(840, 550, 860, 580)),
        DocOCRLine(text="0", confidence=0.82, page=1, bbox=BoundingBox(865, 550, 885, 580)),
        DocOCRLine(text="8", confidence=0.82, page=1, bbox=BoundingBox(890, 550, 910, 580)),
        DocOCRLine(text="1", confidence=0.82, page=1, bbox=BoundingBox(915, 550, 935, 580)),
    ]
    p1_lines = [
        DocOCRLine(text="Government of India", confidence=0.86, page=2, bbox=BoundingBox(200, 120, 550, 160)),
        DocOCRLine(text="ARJUN KUMAR RAO", confidence=0.89, page=2, bbox=BoundingBox(200, 200, 500, 230)),
        DocOCRLine(text="S/O Late Mchan Reo", confidence=0.72, page=2, bbox=BoundingBox(200, 240, 520, 270)),
        DocOCRLine(text="Telangana500081", confidence=0.85, page=2, bbox=BoundingBox(200, 320, 480, 350)),
        DocOCRLine(text="4305 6179 2352", confidence=0.90, page=2, bbox=BoundingBox(200, 420, 520, 460)),
    ]

    res = process_15_pdf(
        str(pdf_path),
        RapidOCREngine(),
        StampDetector(),
        {},
        1,
        1,
        precomputed_page_records=[
            {"page_number": 1, "lines": p0_lines, "low_confidence_lines": []},
            {"page_number": 2, "lines": p1_lines, "low_confidence_lines": []},
        ],
    )
    assert res["address_details"]["door_or_house_no"] == "12-4-88/A"
    assert res["address_details"]["street_or_village"] == "Station Road"
    assert res["address_details"]["locality_or_tehsil"] == "Madhapur"
    assert res["address_details"]["city_or_district"] == "Hyderabad"
    assert res["address_details"]["state"] == "Telangana"
    assert res["address_details"]["pincode"] == "500081"
    assert "110070" in res["address_details"]["corporate_header_pins_excluded"]
    assert res["attached_proof_document"]["pincode"] == "500081"
    # Higher-confidence primary form reading must win over degraded Page 2 S/O reading
    assert res["subscriber_details"]["father_or_husband_name"] == "Late Mohan Rao"
    assert res["subscriber_details"]["relative_name_form"] == "Late Mohan Rao"
    assert res["subscriber_details"]["relative_name_proof"] == "Late Mchan Reo"


def test_phase3b_missing_house_and_missing_or_boilerplate_pin_no_fabrication(tmp_path):
    """Tests #2, #4: Never fabricate '1-1' house no or accept boilerplate PIN; compare_pincode never returns EXACT_MATCH."""
    from validation.telecom_reconciliation import compare_pincode, SyncMatchLevel
    from app.models.document import BoundingBox, OCRLine as DocOCRLine
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector

    lvl_bp, score_bp, _ = compare_pincode("110070", None)
    assert lvl_bp != SyncMatchLevel.EXACT_MATCH
    assert score_bp == 0.0

    lvl_miss, score_miss, _ = compare_pincode(None, None)
    assert lvl_miss == SyncMatchLevel.INSUFFICIENT_EVIDENCE
    assert score_miss < 1.0

    doc = fitz.open()
    doc.new_page(width=1000, height=1400)
    pdf_path = tmp_path / "missing_addr.pdf"
    doc.save(str(pdf_path))
    doc.close()

    p0_lines = [
        DocOCRLine(text="-Registeredaddress:BhartiAirtel,NewDelhi-110070", confidence=0.80, page=1, bbox=BoundingBox(50, 50, 600, 80)),
        DocOCRLine(text="Customer Name: TEST PERSON", confidence=0.85, page=1, bbox=BoundingBox(50, 120, 400, 150)),
    ]
    res = process_15_pdf(
        str(pdf_path),
        RapidOCREngine(),
        StampDetector(),
        {},
        1,
        1,
        precomputed_page_records=[{"page_number": 1, "lines": p0_lines, "low_confidence_lines": []}],
    )
    assert res["address_details"]["door_or_house_no"] == "NOT_EXTRACTED"
    assert res["address_details"]["pincode"] is None
    assert res["address_details"]["state"] == "NOT_EXTRACTED"


def test_spatial_kv_rejects_operator_wise_email_id_and_garbled_keys():
    from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine

    engine = SpatialKeyValueAssociationEngine()
    lines = [
        DocOCRLine(
            text="Number of Mobile connections held in the name of Applicant* (Operator-wise)",
            confidence=0.90,
            page=1,
            bbox=BoundingBox(50, 900, 620, 925),
        ),
        DocOCRLine(
            text="Father's/Mother's/",
            confidence=0.88,
            page=1,
            bbox=BoundingBox(50, 300, 220, 320),
        ),
        DocOCRLine(
            text="E-maa ID",
            confidence=0.85,
            page=1,
            bbox=BoundingBox(50, 355, 160, 375),
        ),
        DocOCRLine(
            text="04_08_23: stamp_noise",
            confidence=0.65,
            page=1,
            bbox=BoundingBox(700, 300, 860, 325),
        ),
        DocOCRLine(
            text="33dhoag_1: garbled",
            confidence=0.60,
            page=1,
            bbox=BoundingBox(50, 420, 220, 445),
        ),
    ]
    assocs = engine.extract_associations(lines, page_width=1000.0, page_height=1400.0, page_number=1)
    assert "applicant_name" not in assocs or assocs["applicant_name"].value_text != "wise)"
    assert "father_name" not in assocs or "maa" not in assocs["father_name"].value_text.lower()
    assert not any(k.startswith(("04_08", "33dhoag")) for k in assocs.keys())


def test_empty_comb_boxes_and_printed_ocr_do_not_produce_false_illegible():
    from handwriting.comb_recognizer import CombCharacterRecognizer, HandwrittenCharacterCell
    from handwriting.htr_engine import HandwritingRecognitionEngine

    # Empty comb box with outer dark grid borders & bright interior paper
    cell = np.full((48, 38, 3), 245, dtype=np.uint8)
    cell[0:3, :] = 60
    cell[-3:, :] = 60
    cell[:, 0:3] = 60
    cell[:, -3:] = 60
    recog = CombCharacterRecognizer()
    cell_res: HandwrittenCharacterCell = recog.recognize_single_cell(cell, cell_index=0)
    assert cell_res.is_empty is True

    # Page with printed OCR text and an empty 6-cell comb grid -> 0 illegible fields
    page_img = np.full((400, 800, 3), 250, dtype=np.uint8)
    for i in range(6):
        x = 50 + i * 32
        cv2.rectangle(page_img, (x, 200), (x + 30, 236), (40, 40, 40), 2)
    printed_line = DocOCRLine(
        text="POSTPAID CUSTOMER RELATIONSHIP FORM",
        confidence=0.92,
        page=1,
        bbox=BoundingBox(40, 40, 520, 70),
    )
    htr = HandwritingRecognitionEngine()
    res = htr.analyze_page_handwriting(page_img_bgr=page_img, ocr_lines=[printed_line], page_num=1, save_crops=False)
    assert res["telemetry"].illegible_fields_count == 0
    assert not any(not f.is_legible for f in res["handwritten_fields"].values())


def test_phase3d_blank_paper_crop_does_not_trigger_signature_otsu_false_positive(tmp_path):
    """Blank near-white paper (min >= 220, low contrast) must not produce Otsu fake strokes."""
    from handwriting.signature_detector import SignatureDetector

    det = SignatureDetector(evidence_dir=tmp_path)
    blank_paper = np.full((85, 560, 3), 254, dtype=np.uint8)
    blank_paper[:, :40] = 232  # subtle vignette >= 228 like sig_a57a9555.png
    res = det.detect_in_crop(blank_paper, nearby_label="signature")
    assert res.detected is False
    assert res.status == "not_detected"
    assert res.confidence == 0.0
    assert res.rejection_reason == "blank_low_contrast_crop"


def test_phase3d_refine_visual_bbox_preserves_signature_below_printed_header():
    """Printed header above horizontal divider must not truncate lower cursive signature box."""
    from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
    from extraction.egm_models import EGMRegionType

    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    # EGM raw box [700, 700, 920, 820] -> header above divider y=745, blue signature below y=745
    cv2.putText(img, "for usage of airtel", (710, 730), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    cv2.line(img, (700, 745), (920, 745), (10, 10, 10), 2)
    pts = np.array([[720, 795], [755, 765], [790, 800], [835, 760], [885, 798]], np.int32)
    cv2.polylines(img, [pts.reshape((-1, 1, 2))], False, (180, 50, 20), 3, cv2.LINE_AA)

    ocr_lines = [
        DocOCRLine(
            text="for usage of airtel",
            confidence=0.90,
            page=1,
            bbox=BoundingBox(x1=710, y1=712, x2=890, y2=736),
        )
    ]
    engine = NVIDIAEGM4BVisualGroundingEngine(enable_native=False)
    bbox = engine.normalize_and_validate_bbox((700, 700, 920, 820), 1000, 1000, region_type=EGMRegionType.SIGNATURE)
    refined = engine.refine_visual_bbox(bbox, EGMRegionType.SIGNATURE, 1000, 1000, ocr_lines=ocr_lines, image_bgr=img)
    assert refined is not None and refined.is_valid
    assert refined.y2_pixel >= 790
    assert refined.original_norm_bbox == [700.0, 700.0, 920.0, 820.0]


def test_phase3d_caf_audit_verification_does_not_equate_corporate_text_to_sig_or_stamp(tmp_path):
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector
    from enterprise_kyc_extractor.parser import AirtelCAFParser

    doc = fitz.open()
    doc.new_page(width=1000, height=1400)
    pdf_path = tmp_path / "corp_text_only.pdf"
    doc.save(str(pdf_path))
    doc.close()

    p0_lines = [
        DocOCRLine(text="BHARTI AIRTEL LIMITED", confidence=0.95, page=1, bbox=BoundingBox(50, 40, 450, 70)),
        DocOCRLine(text="Customer Name: TEST USER", confidence=0.90, page=1, bbox=BoundingBox(50, 120, 400, 150)),
    ]
    res = process_15_pdf(
        str(pdf_path),
        RapidOCREngine(),
        StampDetector(),
        {},
        1,
        1,
        precomputed_page_records=[{"page_number": 1, "lines": p0_lines, "low_confidence_lines": []}],
    )
    assert res["digital_signature"]["is_digitally_signed"] is False

    parser = AirtelCAFParser(evidence_dir=tmp_path / "ev")
    rec = parser._build_record_from_pipeline(res, threshold=0.85, start_time=0.0)
    assert rec.audit.customer_photo_detected is False
    assert rec.audit.customer_signature_detected is False
    assert rec.audit.retailer_stamp_detected is False


def test_phase3e_compliance_reconciler_blocks_auto_approved_on_unresolved_defects():
    """Tests #14: Top-level status and validation_results must agree when critical defects exist."""
    from validation.unified_compliance_engine import reconcile_post_extraction_compliance

    val_res = {
        "compliance_decision": "AUTO_APPROVED",
        "review_required": False,
        "threshold_used": 0.85,
        "manual_review_queue": {
            "requires_human_review": False,
            "escalation_level": "NONE",
            "total_flagged_fields": 0,
            "items_to_review": [],
            "reviewer_instructions": "All thresholds satisfied.",
        },
        "audit_verification": {
            "customer_photo_detected": True,
            "customer_signature_detected": False,
            "retailer_stamp_detected": False,
            "audit_flags": [],
        },
    }
    extracted = {"house_or_flat": "NOT_EXTRACTED", "pin_code": "NOT_EXTRACTED"}
    updated, blockers = reconcile_post_extraction_compliance(
        doc_type="airtel_caf",
        extracted_data=extracted,
        validation_results=val_res,
        missing_fields=[],
        illegible_count=0,
        recon_decision="AUTO_APPROVE",
        recon_reasons=[],
    )
    assert "PIN_CODE_UNRESOLVED" in blockers
    assert "HOUSE_NUMBER_UNRESOLVED" in blockers
    assert "CUSTOMER_SIGNATURE_UNVERIFIED" in blockers
    assert "RETAILER_STAMP_UNVERIFIED" in blockers
    assert updated["compliance_decision"] == "MAP_TO_MANUAL_REVIEW"
    assert updated["review_required"] is True
    assert updated["manual_review_queue"]["requires_human_review"] is True
    assert updated["manual_review_queue"]["total_flagged_fields"] >= 4




