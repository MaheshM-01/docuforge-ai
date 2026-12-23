"""
DocuForge AI — Phase 5 Mandatory Targeted Bug-Fix & Contract Test Suite
========================================================================
Verifies every confirmed defect fixed from the exact source-level bug trace:
1. Photo prediction normalization, photo_verifier routing, empty-box rejection, final response metadata.
2. Signature genuine acceptance vs printed paragraph / rule-line rejection vs ambiguous needs_review.
3. Stamp genuine acceptance vs pen-slash / non-stamp rejection.
4. Status contradiction elimination (detected=False -> not_detected, never extracted).
5. Confidence source separation (localization_score, detection_score, ocr_confidence, calibrated_probability).
6. Geometry validity vs semantic target validity separation.
7. Crop and overlay coordinate roundtrip alignment.
8. Strict parser label/JSON/bounds/think-block/ambiguity checks + diagnostics.
9. Dynamic 2-page & 3-page attachment detection independent of OCR readability + explained 0.0 scores.
10. API inference_status vs extraction_quality_status separation.
"""

import os
import cv2
import numpy as np
import pytest

from extraction.egm_models import (
    EGMRegionType,
    EGMBoundingBox,
    EGMRegion,
    EGMExtractedField,
)
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from extraction.cross_page_reconciliation import CrossPageReconciliationEngine
from handwriting.signature_detector import SignatureDetector
from preprocessing.stamp_detector import StampDetector


class _MockOCRLine:
    def __init__(self, text: str, bbox: tuple):
        self.text = text
        self.bbox_processed = bbox


class TestBug1PhotoPipeline:
    def test_photo_prediction_reaches_photo_verifier(self, tmp_path):
        raw_out = (
            "<think>Top right has photo at [999, 999, 1000, 1000]</think>\n"
            '```json\n[{"bbox_2d": [750, 50, 950, 250], "label": "the applicant photograph in the image"}]\n```'
        )
        reasons = []
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(
            raw_out, expected_label="applicant_photograph", rejection_reasons=reasons
        )
        assert len(parsed) == 1
        assert parsed[0][1] == [750.0, 50.0, 950.0, 250.0]

        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        assert eng._determine_target_engine(EGMRegionType.APPLICANT_PHOTOGRAPH) == "photo_verifier"

    def test_photo_verification_result_reaches_final_response(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        page_img = np.ones((1000, 800, 3), dtype=np.uint8) * 255
        # Place rich portrait patch in top right
        portrait = np.random.randint(65, 195, (200, 160, 3), dtype=np.uint8)
        portrait[40:75, 55:105] = [180, 150, 120]
        portrait[110:170, 40:120] = [50, 70, 180]
        page_img[50:250, 600:760] = portrait

        bbox = eng.normalize_and_validate_bbox((750.0, 50.0, 950.0, 250.0), 800, 1000, EGMRegionType.APPLICANT_PHOTOGRAPH)
        crop, crop_path = eng.crop_region(page_img, bbox, "doc_photo_res", 1, "reg_applicant_photograph_01")
        region = EGMRegion(
            region_id="reg_applicant_photograph_01",
            region_type=EGMRegionType.APPLICANT_PHOTOGRAPH,
            field_label="applicant_photograph",
            page_number=1,
            bbox=bbox,
            confidence=bbox.localization_confidence,
            crop_path=crop_path,
            target_engine="photo_verifier",
        )
        field = eng.route_crop_and_extract(crop, region, "doc_photo_res")
        assert field.extraction_engine == "photo_verifier"
        assert field.extraction_status == "extracted"
        assert field.ocr_confidence is None
        assert field.detection_score is not None and field.detection_score >= 0.70
        assert isinstance(field.extracted_value, dict)
        assert field.extracted_value["photo_detected"] is True
        assert field.extracted_value["presence"] == "detected"

    def test_empty_photo_box_not_accepted(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        # Empty white rectangle WITH thick dark border outline (traps naive full-crop variance checks)
        empty_box = np.ones((220, 170, 3), dtype=np.uint8) * 255
        cv2.rectangle(empty_box, (2, 2), (167, 217), (10, 10, 10), 4)

        is_photo, presence, score, meta = eng.verify_photograph_crop(empty_box)
        assert is_photo is False
        assert presence == "not_detected"
        assert meta["photo_detected"] is False


class TestBug2SignatureDetector:
    def test_genuine_signature_accepted(self, tmp_path):
        det = SignatureDetector(evidence_dir=tmp_path)
        crop = np.ones((140, 260, 3), dtype=np.uint8) * 255
        pts = np.array([[25, 70], [70, 25], [115, 85], [160, 30], [210, 65]], np.int32)
        cv2.polylines(crop, [pts.reshape((-1, 1, 2))], False, (180, 60, 20), 3, cv2.LINE_AA)
        cv2.putText(crop, "04/08/23", (55, 118), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.7, (170, 55, 20), 2)

        res = det.detect_in_crop(crop, nearby_label="signature")
        assert res.detected is True
        assert res.status == "extracted"
        assert res.is_confidence_calibrated is False

    def test_printed_paragraph_rejected_as_signature(self, tmp_path):
        det = SignatureDetector(evidence_dir=tmp_path)
        # 2-line printed legal clause (fewer than 3 lines, black printed ink)
        crop = np.ones((100, 420, 3), dtype=np.uint8) * 255
        cv2.putText(crop, "The subscriber confirms that all details", (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(crop, "provided on this application are true.", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)

        res = det.detect_in_crop(crop, nearby_label="signature")
        assert res.detected is False
        assert res.status == "not_detected"

    def test_empty_straight_rule_border_rejected_as_signature(self, tmp_path):
        det = SignatureDetector(evidence_dir=tmp_path)
        crop = np.ones((90, 260, 3), dtype=np.uint8) * 255
        cv2.line(crop, (5, 75), (255, 75), (20, 20, 20), 2)

        res = det.detect_in_crop(crop, nearby_label="signature")
        assert res.detected is False
        assert res.status == "not_detected"


class TestBug3And4And5StampStatusGeometryConfidence:
    def test_genuine_stamp_accepted(self):
        det = StampDetector()
        crop = np.ones((220, 220, 3), dtype=np.uint8) * 255
        cv2.circle(crop, (110, 110), 75, (180, 40, 120), 4)
        cv2.circle(crop, (110, 110), 52, (180, 40, 120), 2)
        cv2.putText(crop, "AIRTEL", (65, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 40, 120), 2)

        res = det.detect_stamps(crop)
        assert len(res) >= 1

    def test_non_stamp_sparse_pen_slash_rejected(self):
        det = StampDetector()
        # Blank crop with just a thin diagonal blue pen check mark across white paper
        crop = np.ones((180, 280, 3), dtype=np.uint8) * 255
        cv2.line(crop, (80, 120), (140, 40), (210, 60, 30), 4)
        cv2.line(crop, (140, 40), (155, 130), (210, 60, 30), 4)

        res = det.detect_stamps(crop)
        assert len(res) == 0

    def test_detected_false_never_maps_to_extracted_and_separates_semantic_validity(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        # Geometrically valid rectangle for STAMP (100x100 on 1000x1000 -> area_ratio=0.01, aspect=1.0),
        # but blank white paper -> semantically NOT a stamp!
        page_img = np.ones((1000, 1000, 3), dtype=np.uint8) * 255
        bbox = eng.normalize_and_validate_bbox((500, 100, 600, 200), 1000, 1000, EGMRegionType.STAMP)
        assert bbox.geometry_valid is True

        crop, crop_path = eng.crop_region(page_img, bbox, "doc_stamp_test", 1, "reg_stamp_01")
        region = EGMRegion(
            region_id="reg_stamp_01",
            region_type=EGMRegionType.STAMP,
            field_label="stamp",
            page_number=1,
            bbox=bbox,
            confidence=bbox.localization_confidence,
            crop_path=crop_path,
            target_engine="stamp_detector",
        )
        ef = eng.route_crop_and_extract(crop, region, "doc_stamp_test")
        assert ef.extracted_value["detected"] is False
        assert ef.inference_status == "success"
        assert ef.extraction_status == "not_detected"
        assert ef.extraction_status != "extracted"
        assert ef.geometry_valid is True
        assert ef.semantic_target_valid is False
        assert ef.visual_detection_success is False

    def test_confidence_sources_remain_distinct(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        crop = np.ones((140, 260, 3), dtype=np.uint8) * 255
        pts = np.array([[25, 70], [70, 25], [115, 85], [160, 30], [210, 65]], np.int32)
        cv2.polylines(crop, [pts.reshape((-1, 1, 2))], False, (180, 60, 20), 3, cv2.LINE_AA)

        bbox = eng.normalize_and_validate_bbox((100, 100, 360, 240), 1000, 1000, EGMRegionType.SIGNATURE)
        region = EGMRegion(
            region_id="reg_sig_01",
            region_type=EGMRegionType.SIGNATURE,
            field_label="signature",
            page_number=1,
            bbox=bbox,
            confidence=bbox.localization_confidence,
            target_engine="signature_detector",
        )
        ef = eng.route_crop_and_extract(crop, region, "doc_conf_test")
        assert ef.localization_score == round(bbox.localization_confidence, 4)
        assert ef.detection_score is not None
        assert ef.ocr_confidence is None
        assert ef.calibrated_probability is None
        assert ef.is_confidence_calibrated is False

    def test_invalid_geometry_rejected(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        assert eng.normalize_and_validate_bbox((500, 100, 200, 300), 1000, 1000) is None
        oversized = eng.normalize_and_validate_bbox((50, 50, 900, 900), 1000, 1000, EGMRegionType.STAMP)
        assert oversized.is_valid is False
        assert oversized.geometry_valid is False

    def test_crop_and_overlay_coordinates_align(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img = np.ones((600, 800, 3), dtype=np.uint8) * 245
        bbox = eng.normalize_and_validate_bbox((100, 200, 300, 400), 800, 600, EGMRegionType.APPLICANT_PHOTOGRAPH)
        orig_px = (bbox.x1_pixel, bbox.y1_pixel, bbox.x2_pixel, bbox.y2_pixel)

        crop, c_path = eng.crop_region(img, bbox, "doc_align", 1, "reg_photo_01", padding=6)
        assert (bbox.x1_pixel, bbox.y1_pixel, bbox.x2_pixel, bbox.y2_pixel) == orig_px
        assert bbox.crop_padding == 6
        assert bbox.crop_x1_pixel == orig_px[0] - 6
        assert bbox.crop_y1_pixel == orig_px[1] - 6
        assert bbox.crop_x2_pixel == orig_px[2] + 6
        assert bbox.crop_y2_pixel == orig_px[3] + 6
        assert crop.shape[1] == (bbox.crop_x2_pixel - bbox.crop_x1_pixel)
        assert crop.shape[0] == (bbox.crop_y2_pixel - bbox.crop_y1_pixel)

        reg = EGMRegion(
            region_id="reg_photo_01",
            region_type=EGMRegionType.APPLICANT_PHOTOGRAPH,
            field_label="applicant_photograph",
            page_number=1,
            bbox=bbox,
            confidence=bbox.localization_confidence,
            crop_path=c_path,
            target_engine="photo_verifier",
        )
        overlay_path = eng.generate_annotated_page_overlay(img, [reg], "doc_align", 1)
        assert overlay_path is not None and os.path.exists(overlay_path)


class TestBug7ParserStrictness:
    def test_parser_rejects_incorrect_labels_and_logs_reason(self):
        raw_json = '[{"bbox_2d": [100, 200, 300, 400], "label": "signature"}]'
        reasons = []
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(
            raw_json, expected_label="applicant_photograph", rejection_reasons=reasons
        )
        assert parsed == []
        assert any("label_mismatch" in r for r in reasons)

    def test_parser_rejects_malformed_out_of_range_think_and_ambiguous_output(self):
        # 1. Numbers inside <think> must never leak out
        raw_think = "<think>Maybe [10, 20, 30, 40] or stamp [50, 60, 70, 80]?</think>\nNo object found."
        reasons_t = []
        assert NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_think, expected_label="stamp", rejection_reasons=reasons_t) == []

        # 2. Malformed JSON & out-of-range coordinates
        raw_bad = '```json\n[{"bbox_2d": [10, 20, 1500, 400], "label": "stamp"}, {"broken": ]]\n```'
        reasons_b = []
        assert NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_bad, expected_label="stamp", rejection_reasons=reasons_b) == []
        assert any("malformed_json" in r or "out_of_range" in r for r in reasons_b)

        # 3. Support native box_2d key cleanly
        raw_box2d = '{"box_2d": [200, 300, 400, 500], "label": "applicant photograph"}'
        parsed_box2d = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_box2d, expected_label="applicant_photograph")
        assert len(parsed_box2d) == 1
        assert parsed_box2d[0][1] == [200.0, 300.0, 400.0, 500.0]


class TestBug6ReconciliationAndAPIStatus:
    def test_attachment_detection_works_on_two_and_three_page_packets(self, tmp_path):
        eng = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)

        p1 = np.ones((700, 500, 3), dtype=np.uint8) * 255
        p1_lines = [
            _MockOCRLine("Applicant Name: Venkatesh Rao Malladi", (40, 80, 380, 110)),
            _MockOCRLine("Document Number: 406821599617", (40, 140, 320, 170)),
            _MockOCRLine("PIN: 500016", (40, 200, 180, 230)),
        ]
        # Portrait proof page (like UIDAI Aadhaar letter) -> NOT landscape!
        p2 = np.ones((700, 500, 3), dtype=np.uint8) * 255
        p2_lines = [
            _MockOCRLine("Government of India", (80, 60, 320, 90)),
            _MockOCRLine("Enrollment No.: 2017/79853/06476", (80, 110, 360, 135)),
            _MockOCRLine("Malladi Venkatesh Rac", (80, 160, 320, 190)),
            _MockOCRLine("S/O Late Satyanarayana", (80, 195, 320, 220)),
            _MockOCRLine("AndhraPradash500016", (80, 230, 300, 255)),
            _MockOCRLine("Your Aadhaar No.: 4068 2159 9617", (80, 290, 380, 320)),
        ]

        res_2p = eng.process_document_pages([(1, p1, p1_lines), (2, p2, p2_lines)], "two_page.pdf", "doc_2p_recon")
        rec2 = res_2p.cross_page_reconciliation
        assert rec2["attachment_detected"] is True
        assert rec2["attachment_page"] == 2
        assert rec2["attachment_readable"] is True
        assert rec2["identity_fields_extracted"] is True
        assert rec2["identity_fields_matched"] is True
        assert rec2["reconciliation_score"] >= 80.0
        assert res_2p.inference_status in ("native_success", "adaptive_grounding_active")
        assert res_2p.extraction_quality_status in ("complete", "partial", "needs_review")

        # 3-page packet with Page 2 T&C and Page 3 Aadhaar
        p_tc = np.ones((700, 500, 3), dtype=np.uint8) * 255
        p_tc_lines = [_MockOCRLine("Terms and Conditions of Service", (40, 50, 420, 80))]
        res_3p = eng.process_document_pages([(1, p1, p1_lines), (2, p_tc, p_tc_lines), (3, p2, p2_lines)], "three_page.pdf", "doc_3p_recon")
        rec3 = res_3p.cross_page_reconciliation
        assert rec3["attachment_detected"] is True
        assert rec3["attachment_page"] == 3
        assert rec3["reconciliation_score"] >= 80.0

    def test_unreadable_attachment_preserves_presence_and_explains_zero_score(self):
        recon = CrossPageReconciliationEngine()
        res = recon.reconcile_document(
            document_id="doc_unreadable",
            form_data={},
            proof_data={
                "is_attached_proof_present": True,
                "attachment_readable": False,
                "proof_category": "identity_attachment",
            },
            total_pages=2,
            form_page=1,
            proof_page=2,
        )
        assert res.attachment_detected is True
        assert res.is_attached_proof_present is True
        assert res.attachment_readable is False
        assert res.reconciliation_score == 0.0
        assert res.requires_manual_review is True
        assert len(res.defects_detected) >= 1
        assert res.zero_score_reason is not None
