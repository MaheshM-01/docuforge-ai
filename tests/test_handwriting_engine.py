"""
DocuForge AI — Advanced Handwriting Recognition & Extraction Engine Test Suite (Phase 14)
======================================================================================
Tests:
1. Stroke and Text-Type Classification (Printed vs Handwritten vs Stamp vs Signature)
2. Comb-Box Character Recognition & Disambiguation (O->0, 1->I, S->5, etc.)
3. Zero-Hallucination on Empty / Blank Comb Cells
4. Signature Anchor Detection and Evidence Cropping
5. Handwriting Telemetry Compilation
6. End-to-End Universal Extractor Handwriting Integration
"""

import os
import shutil
import tempfile
from pathlib import Path
import numpy as np
import cv2
import pytest

from handwriting.models import (
    HandwritingType,
    StrokeQuality,
    TextZoneType,
    HandwrittenFieldResult,
    SignatureResult,
    HandwritingTelemetry
)
from handwriting.classifier import TextTypeClassifier
from handwriting.comb_recognizer import CombCharacterRecognizer
from handwriting.signature_detector import SignatureDetector
from handwriting.htr_engine import HandwritingRecognitionEngine
from extraction.universal_extractor import UniversalDocumentExtractor


@pytest.fixture
def test_dirs():
    tmp = tempfile.mkdtemp(prefix="test_htr_")
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


def create_printed_text_crop() -> np.ndarray:
    """Creates synthetic uniform printed high-contrast text."""
    img = np.ones((40, 180, 3), dtype=np.uint8) * 255
    cv2.putText(img, "DOCUFORGE AI", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def create_handwritten_stroke_crop() -> np.ndarray:
    """Creates synthetic variable stroke simulated handwriting."""
    img = np.ones((50, 160, 3), dtype=np.uint8) * 255
    # Irregular curving freeform line with variable pressure and thickness
    cv2.line(img, (15, 35), (40, 15), (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(img, (40, 15), (75, 42), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(img, (75, 42), (110, 20), (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(img, (110, 20), (145, 30), (0, 0, 0), 5, cv2.LINE_AA)
    cv2.circle(img, (75, 42), 5, (0, 0, 0), -1)
    return img


def create_stamp_crop() -> np.ndarray:
    """Creates a high-saturation blue/purple ink oval seal."""
    img = np.ones((80, 120, 3), dtype=np.uint8) * 255
    # Purple/blue oval and text
    cv2.ellipse(img, (60, 40), (45, 25), 0, 0, 360, (220, 20, 20), 3)
    cv2.putText(img, "AUTHORIZED", (18, 44), cv2.FONT_HERSHEY_PLAIN, 1.1, (220, 20, 20), 2)
    return img


# =============================================================================
# 1. Text Type Classifier Tests
# =============================================================================
class TestTextTypeClassifier:

    def test_classify_printed_crop(self):
        classifier = TextTypeClassifier()
        crop = create_printed_text_crop()
        z_type, conf, qual = classifier.classify_crop(crop)
        assert z_type == TextZoneType.PRINTED
        assert conf >= 0.70

    def test_classify_handwritten_crop(self):
        classifier = TextTypeClassifier()
        crop = create_handwritten_stroke_crop()
        z_type, conf, qual = classifier.classify_crop(crop)
        assert z_type in (TextZoneType.HANDWRITTEN, TextZoneType.SIGNATURE)
        assert conf > 0.50

    def test_classify_stamp_crop(self):
        classifier = TextTypeClassifier()
        crop = create_stamp_crop()
        z_type, conf, qual = classifier.classify_crop(crop)
        assert z_type == TextZoneType.STAMP_OR_SEAL
        assert conf >= 0.70


# =============================================================================
# 2. Comb Box Recognizer Tests
# =============================================================================
class TestCombCharacterRecognizer:

    def test_zero_hallucination_empty_cell(self):
        recognizer = CombCharacterRecognizer()
        # Pure white cell with outer comb border
        blank_cell = np.ones((50, 40, 3), dtype=np.uint8) * 255
        cv2.rectangle(blank_cell, (0, 0), (39, 49), (0, 0, 0), 1)

        cleaned = recognizer.clean_cell_borders(blank_cell)
        cell_res = recognizer.recognize_cell(cleaned, cell_index=0, expected_charset="NUMERIC")
        assert cell_res.is_empty is True
        assert cell_res.character is None
        assert cell_res.confidence == 1.0

    def test_numeric_lexicon_disambiguation(self):
        recognizer = CombCharacterRecognizer()
        assert recognizer.disambiguate_character("O", "NUMERIC") == "0"
        assert recognizer.disambiguate_character("o", "NUMERIC") == "0"
        assert recognizer.disambiguate_character("I", "NUMERIC") == "1"
        assert recognizer.disambiguate_character("l", "NUMERIC") == "1"
        assert recognizer.disambiguate_character("S", "NUMERIC") == "5"
        assert recognizer.disambiguate_character("s", "NUMERIC") == "5"
        assert recognizer.disambiguate_character("B", "NUMERIC") == "8"
        assert recognizer.disambiguate_character("Z", "NUMERIC") == "2"

    def test_alphabetic_lexicon_disambiguation(self):
        recognizer = CombCharacterRecognizer()
        assert recognizer.disambiguate_character("0", "ALPHABETIC") == "O"
        assert recognizer.disambiguate_character("1", "ALPHABETIC") == "I"
        assert recognizer.disambiguate_character("5", "ALPHABETIC") == "S"
        assert recognizer.disambiguate_character("8", "ALPHABETIC") == "B"
        assert recognizer.disambiguate_character("2", "ALPHABETIC") == "Z"

    def test_clean_cell_borders(self):
        recognizer = CombCharacterRecognizer()
        boxed = np.ones((60, 50, 3), dtype=np.uint8) * 255
        # Draw dark outer borders
        boxed[0:3, :] = 0
        boxed[-3:, :] = 0
        boxed[:, 0:3] = 0
        boxed[:, -3:] = 0

        cleaned = recognizer.clean_cell_borders(boxed)
        assert cleaned is not None
        # Verify borders are cleared
        assert np.all(cleaned[0:2, :] == 255)
        assert np.all(cleaned[-2:, :] == 255)


# =============================================================================
# 3. Signature Detector Tests
# =============================================================================
class TestSignatureDetector:

    def test_detect_signature_present(self, test_dirs):
        detector = SignatureDetector(evidence_dir=test_dirs)
        page_img = np.ones((600, 800, 3), dtype=np.uint8) * 255

        # Draw simulated signature in ROI above anchor with flowing curves
        pts = np.array([[210, 310], [250, 280], [290, 330], [340, 275], [390, 320]], np.int32)
        cv2.polylines(page_img, [pts.reshape((-1, 1, 2))], False, (140, 40, 20), 3, cv2.LINE_AA)
        cv2.circle(page_img, (300, 300), 6, (140, 40, 20), -1)

        anchor_bbox = {"x1": 200, "y1": 340, "x2": 420, "y2": 360}
        res = detector.detect_signature_near_anchor(
            page_img,
            anchor_bbox=anchor_bbox,
            label_text="Signature of Applicant"
        )
        assert res.detected is True
        assert res.confidence >= 0.70
        assert res.crop_path is not None
        assert os.path.exists(res.crop_path)

    def test_signature_absent_on_blank_roi(self, test_dirs):
        detector = SignatureDetector(evidence_dir=test_dirs)
        page_img = np.ones((600, 800, 3), dtype=np.uint8) * 255
        anchor_bbox = {"x1": 200, "y1": 340, "x2": 420, "y2": 360}

        res = detector.detect_signature_near_anchor(
            page_img,
            anchor_bbox=anchor_bbox,
            label_text="Customer Signature"
        )
        assert res.detected is False
        assert res.confidence == 0.0


# =============================================================================
# 4. Handwriting Recognition Engine Integration Tests
# =============================================================================
class TestHandwritingRecognitionEngine:

    def test_engine_initialization(self):
        engine = HandwritingRecognitionEngine()
        assert engine.classifier is not None
        assert engine.comb_recognizer is not None
        assert engine.signature_detector is not None

    def test_analyze_page_telemetry(self, test_dirs):
        engine = HandwritingRecognitionEngine()
        engine.signature_detector.evidence_dir = Path(test_dirs)

        page_img = np.ones((800, 600, 3), dtype=np.uint8) * 255
        # Draw signature
        pts = np.array([[120, 410], [160, 380], [200, 420], [240, 375]], np.int32)
        cv2.polylines(page_img, [pts.reshape((-1, 1, 2))], False, (150, 30, 20), 3, cv2.LINE_AA)
        cv2.circle(page_img, (180, 400), 5, (150, 30, 20), -1)

        from app.models.document import OCRLine, BoundingBox
        anchor_line = OCRLine(
            text="Signature of Applicant",
            confidence=0.95,
            page=1,
            line_index=1,
            bbox=BoundingBox(x1=100, y1=440, x2=300, y2=460)
        )

        res = engine.analyze_page_handwriting(
            page_img_bgr=page_img,
            ocr_lines=[anchor_line],
            page_num=1
        )

        assert len(res["signatures"]) == 1
        assert res["signatures"][0].detected is True
        assert "signature_present" in res["handwriting_evidence"]

        telemetry: HandwritingTelemetry = res["telemetry"]
        assert telemetry.signatures_detected == 1
        assert 1 in telemetry.handwritten_pages_detected
        assert telemetry.average_htr_confidence >= 0.70


# =============================================================================
# 5. Universal Document Extractor Integration Tests
# =============================================================================
class TestUniversalExtractorHandwritingIntegration:

    def test_universal_extractor_populates_handwriting_telemetry(self):
        extractor = UniversalDocumentExtractor()

        # Create a synthetic document image with signature anchor
        doc_img = np.ones((800, 600, 3), dtype=np.uint8) * 255
        cv2.putText(doc_img, "APPLICATION FORM", (150, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(doc_img, "Full Name: John Doe", (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(doc_img, "Signature of Applicant", (50, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw a simulated applicant signature
        pts = np.array([[60, 460], [100, 420], [150, 470], [200, 410], [240, 450]], np.int32)
        cv2.polylines(doc_img, [pts.reshape((-1, 1, 2))], False, (160, 30, 20), 3, cv2.LINE_AA)
        cv2.circle(doc_img, (150, 440), 5, (160, 30, 20), -1)

        success, enc = cv2.imencode(".png", doc_img)
        assert success
        file_bytes = enc.tobytes()

        res = extractor.process(file_bytes=file_bytes, filename="application_form.png")

        assert "handwriting_telemetry" in res
        telemetry = res["handwriting_telemetry"]
        assert "signatures_detected" in telemetry
        assert "comb_box_fields_extracted" in telemetry
        assert "freeform_fields_extracted" in telemetry
        assert "average_htr_confidence" in telemetry
        assert "illegible_fields_count" in telemetry
        assert "handwritten_pages_detected" in telemetry

        # Verify signature detection and evidence
        assert telemetry["signatures_detected"] >= 1
        assert (res.get("validation_results", {}).get("signature_present") is True or res.get("extracted_data", {}).get("signature_present") is True)
        assert "signature_present" in res["field_evidence"]
        sig_ev = res["field_evidence"]["signature_present"]
        assert sig_ev["is_handwritten"] is True
        assert sig_ev["handwriting_type"] == "signature"

    def test_request_isolation_and_zero_hallucination(self):
        extractor = UniversalDocumentExtractor()

        # Two distinct documents with different contents
        img1 = np.ones((400, 400, 3), dtype=np.uint8) * 255
        cv2.putText(img1, "Doc A 12345", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        _, enc1 = cv2.imencode(".png", img1)

        img2 = np.ones((400, 400, 3), dtype=np.uint8) * 255
        cv2.putText(img2, "Doc B 67890", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        _, enc2 = cv2.imencode(".png", img2)

        res1 = extractor.process(enc1.tobytes(), "doc_a.png")
        res2 = extractor.process(enc2.tobytes(), "doc_b.png")

        assert res1["request_id"] != res2["request_id"]
        assert res1["content_hash_sha256"] != res2["content_hash_sha256"]
        assert res1["document_id"] != res2["document_id"]
