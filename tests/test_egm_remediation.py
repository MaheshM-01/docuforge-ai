"""
DocuForge AI — NVIDIA EGM-4B Forensic Audit Remediation Test Suite
===================================================================
Tests the 7 confirmed forensic audit remediations:
1. Applicant photograph: dedicated visual asset verification without CRNN invocation.
2. Signature detection: saturated blue ink accepted, machine-printed text rejected.
3. Stamp geometry: area ratio <= 0.08, aspect ratio 0.45 - 2.2, tall columns trimmed/rejected.
4. Confidence transparency: dynamic plausibility score and is_confidence_calibrated=False.
5. Coordinate consistency: separate crop padding attributes and pixel bounds preservation.
6. Dynamic cross-page reconciliation: dynamic proof page resolution across multi-page packet.
7. Strict parsing: target-label alignment and unlabelled coordinate rejection.
"""

import os
import cv2
import numpy as np
import pytest
from pathlib import Path

from extraction.egm_models import EGMRegionType, EGMBoundingBox, EGMRegion
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from handwriting.signature_detector import SignatureDetector
from extraction.cross_page_reconciliation import CrossPageReconciliationEngine


class DummyOCRLine:
    """Mock OCR Line for structural tests."""
    def __init__(self, text: str, bbox: tuple):
        self.text = text
        self.bbox_processed = type("BBox", (), {
            "x1": bbox[0],
            "y1": bbox[1],
            "x2": bbox[2],
            "y2": bbox[3]
        })()


class TestEGMRemediation:
    """Rigorous acceptance tests for the 7 EGM-4B remediation fixes."""

    # -------------------------------------------------------------------------
    # 1. Applicant Photograph Visual Verifier
    # -------------------------------------------------------------------------
    def test_photograph_routed_to_photo_verifier_no_crnn(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        target_eng = engine._determine_target_engine(EGMRegionType.APPLICANT_PHOTOGRAPH)
        assert target_eng == "photo_verifier", f"Expected 'photo_verifier', got '{target_eng}'"

        # Create a synthetic photo crop (color image with variance)
        photo_crop = np.random.randint(60, 200, (120, 100, 3), dtype=np.uint8)
        # Add high-contrast features resembling a portrait
        photo_crop[30:50, 40:60] = [20, 20, 20]
        photo_crop[70:90, 35:65] = [40, 40, 180]

        bbox = EGMBoundingBox(
            x1_norm=100.0, y1_norm=100.0, x2_norm=200.0, y2_norm=220.0,
            x1_pixel=100, y1_pixel=100, x2_pixel=200, y2_pixel=220,
            width=100, height=120, is_valid=True,
            localization_confidence=0.88, is_confidence_calibrated=False,
            aspect_ratio=0.83, area_ratio=0.012
        )
        region = EGMRegion(
            region_id="reg_photo_01",
            region_type=EGMRegionType.APPLICANT_PHOTOGRAPH,
            field_label="applicant_photograph",
            page_number=1,
            bbox=bbox,
            confidence=0.88,
            prompt="Locate photograph",
            model_provenance="nvidia/EGM-4B",
            target_engine=target_eng
        )

        extracted = engine.route_crop_and_extract(photo_crop, region, "doc_test")
        assert extracted.extraction_engine == "photo_verifier"
        assert extracted.inference_status == "success"
        assert isinstance(extracted.extracted_value, dict)
        assert extracted.extracted_value["photo_detected"] is True
        assert extracted.extracted_value["presence"] == "detected"
        assert extracted.confidence >= 0.90
        # Ensure it was not treated as string OCR text
        assert not isinstance(extracted.extracted_value, str)

    # -------------------------------------------------------------------------
    # 2. Signature Detection: Blue Ink vs Machine Printed Text
    # -------------------------------------------------------------------------
    def test_signature_accepts_saturated_blue_ink(self, tmp_path):
        sig_detector = SignatureDetector(evidence_dir=tmp_path)

        # Create synthetic blue ink signature strokes on white paper
        crop_bgr = np.ones((80, 240, 3), dtype=np.uint8) * 255
        # Draw cursive blue ink strokes (BGR: high blue, low red)
        blue_ink = (210, 80, 20)
        cv2.line(crop_bgr, (20, 50), (60, 25), blue_ink, 2)
        cv2.line(crop_bgr, (60, 25), (100, 60), blue_ink, 2)
        cv2.line(crop_bgr, (100, 60), (140, 20), blue_ink, 2)
        cv2.line(crop_bgr, (140, 20), (180, 55), blue_ink, 3)
        cv2.line(crop_bgr, (180, 55), (220, 45), blue_ink, 2)
        # Add flourish
        cv2.ellipse(crop_bgr, (120, 45), (70, 25), 15, 0, 180, blue_ink, 2)

        is_sig, conf, aspect_r, ink_dens = sig_detector.is_signature_stroke_pattern(crop_bgr)
        assert is_sig is True, f"Blue ink signature was falsely rejected! (conf={conf}, ink_density={ink_dens})"
        assert conf >= 0.70

    def test_signature_rejects_printed_legal_clauses(self, tmp_path):
        sig_detector = SignatureDetector(evidence_dir=tmp_path)

        # Create synthetic machine-printed paragraph text block (Terms & Conditions)
        crop_bgr = np.ones((150, 400, 3), dtype=np.uint8) * 255
        for line_y in [25, 50, 75, 100, 125]:
            cv2.putText(crop_bgr, "1. The subscriber hereby agrees to terms conditions clause", (10, line_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)

        is_sig, conf, aspect_r, ink_dens = sig_detector.is_signature_stroke_pattern(crop_bgr)
        assert is_sig is False, "Machine-printed legal text block was incorrectly accepted as signature!"
        assert conf <= 0.30

    def test_refine_visual_bbox_rejects_printed_clauses_in_signature_box(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img_w, img_h = 1000, 1500

        # Create bounding box covering a paragraph of terms
        bbox = EGMBoundingBox(
            x1_norm=100.0, y1_norm=200.0, x2_norm=600.0, y2_norm=500.0,
            x1_pixel=100, y1_pixel=300, x2_pixel=600, y2_pixel=750,
            width=500, height=450, is_valid=True,
            localization_confidence=0.85, is_confidence_calibrated=False,
            aspect_ratio=1.11, area_ratio=0.15
        )

        # 4 OCR lines containing legal clauses without signature keywords
        ocr_lines = [
            DummyOCRLine("1. Service activation is subject to verification.", (110, 320, 480, 345)),
            DummyOCRLine("2. Tariffs are subject to regulatory updates.", (110, 360, 480, 385)),
            DummyOCRLine("3. The SIM card remains property of the licensee.", (110, 400, 480, 425)),
            DummyOCRLine("4. Dispute resolution jurisdiction shall be Delhi.", (110, 440, 480, 465)),
        ]

        refined = engine.refine_visual_bbox(bbox, EGMRegionType.SIGNATURE, img_w, img_h, ocr_lines=ocr_lines)
        assert refined.is_valid is False
        assert refined.rejection_reason == "machine_printed_text_not_signature"

    # -------------------------------------------------------------------------
    # 3. Stamp Geometry Constraints
    # -------------------------------------------------------------------------
    def test_oversized_stamp_bounding_box_rejected(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img_w, img_h = 4865, 7825  # Page 2 dimensions

        # Page 2 candidate: 33.67% of page area (tall column of terms)
        x1_n, y1_n, x2_n, y2_n = 45.0, 120.0, 480.0, 890.0
        bbox = engine.normalize_and_validate_bbox(
            (x1_n, y1_n, x2_n, y2_n),
            img_w, img_h, region_type=EGMRegionType.STAMP
        )
        assert bbox.is_valid is False
        assert bbox.rejection_reason == "oversized_stamp_exceeds_threshold"

    def test_invalid_aspect_ratio_stamp_rejected(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img_w, img_h = 1000, 1000

        # Narrow vertical sliver: aspect ratio 0.25
        x1_n, y1_n, x2_n, y2_n = 100.0, 100.0, 150.0, 300.0
        bbox = engine.normalize_and_validate_bbox(
            (x1_n, y1_n, x2_n, y2_n),
            img_w, img_h, region_type=EGMRegionType.STAMP
        )
        assert bbox.is_valid is False
        assert bbox.rejection_reason == "invalid_stamp_aspect_ratio"

    # -------------------------------------------------------------------------
    # 4. Confidence Score Calibration Transparency
    # -------------------------------------------------------------------------
    def test_confidence_is_dynamic_and_uncalibrated(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img_w, img_h = 1000, 1000

        # Stamp 1: Perfectly circular (aspect ratio 1.0)
        box1 = engine.normalize_and_validate_bbox((100, 100, 200, 200), img_w, img_h, region_type=EGMRegionType.STAMP)
        # Stamp 2: Slightly non-square (aspect ratio 1.5)
        box2 = engine.normalize_and_validate_bbox((100, 100, 250, 200), img_w, img_h, region_type=EGMRegionType.STAMP)

        assert box1.is_confidence_calibrated is False
        assert box2.is_confidence_calibrated is False
        assert box1.localization_confidence != 0.94  # Must not be the static constant
        assert box2.localization_confidence != 0.94
        assert box1.localization_confidence > box2.localization_confidence  # Circular gets higher plausibility

    # -------------------------------------------------------------------------
    # 5. Coordinate Consistency & Padding Preservation
    # -------------------------------------------------------------------------
    def test_crop_padding_coordinates_preserved_roundtrip(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)
        img = np.ones((500, 500, 3), dtype=np.uint8) * 200

        orig_x1, orig_y1, orig_x2, orig_y2 = 50, 60, 150, 160
        bbox = EGMBoundingBox(
            x1_norm=100.0, y1_norm=120.0, x2_norm=300.0, y2_norm=320.0,
            x1_pixel=orig_x1, y1_pixel=orig_y1, x2_pixel=orig_x2, y2_pixel=orig_y2,
            width=100, height=100, is_valid=True,
            localization_confidence=0.85, is_confidence_calibrated=False,
            aspect_ratio=1.0, area_ratio=0.04
        )

        padding = 8
        crop, crop_path = engine.crop_region(img, bbox, "doc_pad_test", 1, "test_reg", padding=padding)

        assert crop is not None
        assert os.path.exists(crop_path)
        # Original coordinates must be untouched
        assert bbox.x1_pixel == orig_x1
        assert bbox.y1_pixel == orig_y1
        assert bbox.x2_pixel == orig_x2
        assert bbox.y2_pixel == orig_y2

        # Padded coordinates must be explicitly recorded
        assert bbox.crop_x1_pixel == orig_x1 - padding
        assert bbox.crop_y1_pixel == orig_y1 - padding
        assert bbox.crop_x2_pixel == orig_x2 + padding
        assert bbox.crop_y2_pixel == orig_y2 + padding
        assert bbox.crop_padding == padding

        # Physical crop dimensions must match padded bounds exactly
        expected_w = (orig_x2 + padding) - (orig_x1 - padding)
        expected_h = (orig_y2 + padding) - (orig_y1 - padding)
        assert crop.shape[1] == expected_w
        assert crop.shape[0] == expected_h

    # -------------------------------------------------------------------------
    # 6. Cross-Page Form & Proof Reconciliation
    # -------------------------------------------------------------------------
    def test_three_page_packet_dynamic_proof_detection(self, tmp_path):
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False)

        # Page 1: CAF Form (Portrait)
        p1_img = np.ones((700, 500, 3), dtype=np.uint8) * 255
        p1_lines = [
            DummyOCRLine("Airtel Customer Application Form", (50, 50, 450, 80)),
            DummyOCRLine("Applicant Name: RAJESH KUMAR", (50, 120, 350, 145)),
            DummyOCRLine("Mobile Number: 9000000019", (50, 180, 300, 205)),
            DummyOCRLine("Aadhaar: 900000000012", (50, 240, 300, 265)),
        ]

        # Page 2: Terms & Conditions (Portrait)
        p2_img = np.ones((700, 500, 3), dtype=np.uint8) * 255
        p2_lines = [
            DummyOCRLine("Terms and Conditions of Service", (50, 50, 450, 80)),
            DummyOCRLine("1. Definitions and interpretation", (50, 100, 450, 120)),
            DummyOCRLine("2. Provision of telecommunication service", (50, 140, 450, 160)),
        ]

        # Page 3: Aadhaar Card (Landscape card)
        p3_img = np.ones((500, 750, 3), dtype=np.uint8) * 255  # Landscape orientation
        p3_lines = [
            DummyOCRLine("Government of India", (100, 30, 400, 60)),
            DummyOCRLine("Unique Identification Authority of India", (100, 70, 550, 95)),
            DummyOCRLine("RAJESH KUMAR", (100, 150, 300, 180)),
            DummyOCRLine("DOB: 15/08/1990", (100, 200, 250, 225)),
            DummyOCRLine("9000 0000 0013", (100, 350, 400, 390)),
        ]

        pages = [
            (1, p1_img, p1_lines),
            (2, p2_img, p2_lines),
            (3, p3_img, p3_lines)
        ]

        result = engine.process_document_pages(pages, "SYNTH_CAF_HOLD.pdf", "doc_test_3p")
        recon = result.cross_page_reconciliation

        # Must detect attached proof on Page 3 (not Page 2!)
        assert recon["is_attached_proof_present"] is True
        assert recon["proof_category"] in ("aadhaar", "statutory_proof_document")
        # Ensure MISSING_ATTACHMENT is not raised
        assert not any("MISSING_ATTACHMENT" in d for d in recon.get("defects_detected", []))

    # -------------------------------------------------------------------------
    # 7. Strict Grounding Output Parsing
    # -------------------------------------------------------------------------
    def test_parse_grounding_output_rejects_unanchored_coordinates_when_expecting_target(self):
        # Case 1: Expected label is 'stamp', output contains unrelated tag
        raw_out = "<signature>[120, 340, 280, 450]</signature>"
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_out, expected_label="stamp")
        assert len(parsed) == 0, "Parser accepted mismatched XML tag when expecting 'stamp'!"

        # Case 2: Expected label is 'stamp', output contains matching tag
        raw_out_match = "<stamp>[120, 340, 280, 450]</stamp>"
        parsed_match = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_out_match, expected_label="stamp")
        assert len(parsed_match) == 1
        assert parsed_match[0][0] == "stamp"

        # Case 3: Raw bracketed coordinates without label anchoring should be rejected when expected_label is specified
        raw_out_unlabelled = "Here is the region: [100, 200, 300, 400]"
        parsed_unanchored = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_out_unlabelled, expected_label="stamp")
        assert len(parsed_unanchored) == 0, "Parser accepted unlabelled bracketed coordinates when expecting 'stamp'!"

        # Case 4: Raw bracketed coordinates WITH label anchoring should be accepted
        raw_out_anchored = "The official stamp is located at: [100, 200, 300, 400]"
        parsed_anchored = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_out_anchored, expected_label="stamp")
        assert len(parsed_anchored) == 1
        assert parsed_anchored[0][1] == [100.0, 200.0, 300.0, 400.0]
