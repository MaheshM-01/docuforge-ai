"""
DocuForge AI — Phase 1 Unit and Integration Test Suite
======================================================
Tests:
1. NVIDIA EGM-4B Checkpoint Loading, Memory & Telemetry Enforcement (no false success).
2. CPU-Safe TrOCR Handwriting Fallback & Zero-Hallucination Guardrails.
3. Spatial Layout & Key-Value Association Engine:
   - Inline delimiter splitting
   - Horizontal ray-casting (right-scan)
   - Vertical stacked ray-casting (down-scan)
   - Multi-column gutter barrier protection
   - Table envelope boundary protection
   - Form stop-list / boilerplate label rejection
   - Slot-aware character disambiguation
4. End-to-End Universal Extractor Integration.
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import cv2

from app.models.document import OCRLine, BoundingBox
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from extraction.egm_models import EGMBoundingBox, EGMRegion, EGMRegionType
from handwriting.trocr_fallback import TrOCRHandwritingFallbackEngine
from handwriting.htr_engine import HandwritingRecognitionEngine
from extraction.spatial_key_value_engine import (
    SpatialKeyValueAssociationEngine,
    SpatialFieldAssociation,
    FORM_LABEL_STOPLIST
)
from extraction.universal_extractor import UniversalDocumentExtractor


# ==============================================================================
# 1. NVIDIA EGM-4B Tests
# ==============================================================================

class TestEGM4BTelemetryAndGrounding:

    def test_egm_never_reports_fallback_as_native_success(self):
        """Verifies that EGM strictly reports is_native_model_loaded=False when weights are absent."""
        engine = NVIDIAEGM4BVisualGroundingEngine(model_id="nonexistent/model", enable_native=False)
        
        # Create a blank test image
        img = np.ones((600, 800, 3), dtype=np.uint8) * 255
        
        regions, telem = engine.ground_document_page(
            image_bgr=img,
            page_num=1,
            doc_id="test_egm_doc",
            ocr_lines=[]
        )
        
        # Safetensors weights are not present in this local environment
        assert telem.is_native_model_loaded is False, "EGM must not claim native model loaded when weights are absent"
        assert telem.execution_mode == "adaptive_visual_grounding_fallback"
        assert telem.egm_inference_status == "adaptive_visual_grounding_fallback"
        assert telem.safetensors_present is False
        assert telem.fallback_reason is not None

    def test_egm_process_document_pages_status(self):
        """Verifies overall status is 'adaptive_grounding_active' and not 'success'."""
        engine = NVIDIAEGM4BVisualGroundingEngine(model_id="nonexistent/model", enable_native=False)
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255
        
        res = engine.process_document_pages(
            page_images=[(1, img, [])],
            filename="test.png",
            doc_id="test_doc_01"
        )
        
        assert res.is_native_model_loaded is False
        assert res.execution_mode == "adaptive_visual_grounding_fallback"
        assert res.status == "adaptive_grounding_active"
        assert res.safetensors_present is False

    def test_egm_bounding_box_normalization_and_validation(self):
        """Validates coordinates clamping, rejection of negative or inverted boxes."""
        engine = NVIDIAEGM4BVisualGroundingEngine()
        
        # Valid box
        bbox = engine.normalize_and_validate_bbox((100, 100, 500, 400), img_w=1000, img_h=1000)
        assert bbox is not None
        assert bbox.x1_pixel == 100
        assert bbox.y1_pixel == 100
        assert bbox.width == 400
        assert bbox.height == 300
        
        # Inverted box (x2 < x1)
        inv_box = engine.normalize_and_validate_bbox((500, 100, 100, 400), img_w=1000, img_h=1000)
        assert inv_box is None
        
        # Out-of-bounds coordinates (clamped safely)
        clamped = engine.normalize_and_validate_bbox((-50, -50, 1200, 1500), img_w=1000, img_h=1000)
        assert clamped is not None
        assert clamped.x1_pixel == 0
        assert clamped.y1_pixel == 0
        assert clamped.x2_pixel == 1000
        assert clamped.y2_pixel == 1000


# ==============================================================================
# 2. CPU-Safe TrOCR Fallback Tests
# ==============================================================================

class TestTrOCRHandwritingFallback:

    def test_empty_crop_rejection(self):
        """Zero hallucination: rejects None or empty crops with [ILLEGIBLE]."""
        engine = TrOCRHandwritingFallbackEngine()
        
        txt, conf, telem = engine.recognize_handwritten_crop(None)
        assert txt == "[ILLEGIBLE]"
        assert conf == 0.0
        assert telem["outcome"] == "empty_crop"
        
        empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
        txt, conf, telem = engine.recognize_handwritten_crop(empty_arr)
        assert txt == "[ILLEGIBLE]"
        assert conf == 0.0

    def test_tiny_and_uniform_crop_rejection(self):
        """Zero hallucination: rejects small or uniform noise crops with [ILLEGIBLE]."""
        engine = TrOCRHandwritingFallbackEngine()
        
        # Tiny 5x5 crop
        tiny = np.ones((5, 5, 3), dtype=np.uint8) * 200
        txt, conf, _ = engine.recognize_handwritten_crop(tiny)
        assert txt == "[ILLEGIBLE]"
        
        # Uniform blank crop (no ink variance)
        blank = np.ones((40, 150, 3), dtype=np.uint8) * 255
        txt, conf, telem = engine.recognize_handwritten_crop(blank)
        assert txt == "[ILLEGIBLE]"
        assert conf == 0.0
        assert telem["outcome"] == "blank_or_low_contrast"

    def test_trocr_engine_telemetry_isolation(self):
        """Verifies telemetry outputs device='cpu' and transparent fallback reporting."""
        engine = TrOCRHandwritingFallbackEngine()
        sample = np.ones((30, 120, 3), dtype=np.uint8) * 128
        _, _, telem = engine.recognize_handwritten_crop(sample)
        
        assert telem["device"] == "cpu"
        assert "engine_type" in telem
        assert "latency_ms" in telem
        assert telem["is_native_trocr_loaded"] is False

    def test_htr_engine_trocr_integration(self):
        """Verifies HandwritingRecognitionEngine uses the TrOCR fallback."""
        htr = HandwritingRecognitionEngine()
        assert hasattr(htr, "trocr_engine")
        
        blank = np.ones((40, 120, 3), dtype=np.uint8) * 255
        txt, conf = htr.transcribe_handwritten_crop(blank)
        assert txt == "[ILLEGIBLE]"

    def test_low_conf_crnn_with_context_hint_rejected_not_overwritten(self):
        """Regression: 0.40 <= cand_conf < 0.55 with context_hint must reject, never emit hint or 0.70."""
        engine = TrOCRHandwritingFallbackEngine()
        sample = np.ones((45, 220, 3), dtype=np.uint8) * 255
        cv2.line(sample, (20, 20), (190, 28), (20, 20, 20), 2)

        fake_crnn = MagicMock(return_value=([("Mermra", 0.4452)], None))
        with patch.object(engine, "_init_trocr_model", return_value=False), patch.object(
            engine, "_get_crnn_recognizer", return_value=fake_crnn
        ):
            txt, conf, telem = engine.recognize_handwritten_crop(
                sample, context_hint="customer_name", effective_dpi=72.0
            )

        assert txt == "[ILLEGIBLE]"
        assert conf == 0.0
        assert txt != "customer_name"
        assert telem["outcome"] == "low_confidence_rejected"
        assert telem["confidence"] == pytest.approx(0.4452, abs=1e-4)

    def test_empty_ocr_with_context_hint_never_returns_hint(self):
        """Regression: empty CRNN output with context_hint must return [ILLEGIBLE], never hint text."""
        engine = TrOCRHandwritingFallbackEngine()
        sample = np.ones((45, 220, 3), dtype=np.uint8) * 255
        cv2.line(sample, (20, 20), (190, 28), (20, 20, 20), 2)

        for crnn_out in ([], [("", 0.45)]):
            fake_crnn = MagicMock(return_value=(crnn_out, None))
            with patch.object(engine, "_init_trocr_model", return_value=False), patch.object(
                engine, "_get_crnn_recognizer", return_value=fake_crnn
            ):
                txt, conf, telem = engine.recognize_handwritten_crop(
                    sample, context_hint="customer_name", effective_dpi=72.0
                )
            assert txt == "[ILLEGIBLE]"
            assert conf == 0.0
            assert telem["outcome"] == "low_confidence_rejected"

    def test_genuine_ocr_above_threshold_and_slot_disambiguation_preserved(self):
        """Genuine OCR >= 0.55 preserves text/confidence and slot-aware PAN/Aadhaar/mobile healing."""
        engine = TrOCRHandwritingFallbackEngine()
        sample = np.ones((45, 220, 3), dtype=np.uint8) * 255
        cv2.line(sample, (20, 20), (190, 28), (20, 20, 20), 2)

        # Customer name hint leaves genuine OCR text & confidence intact
        fake_name_crnn = MagicMock(return_value=([("R. RAVI", 0.84)], None))
        with patch.object(engine, "_init_trocr_model", return_value=False), patch.object(
            engine, "_get_crnn_recognizer", return_value=fake_name_crnn
        ):
            txt, conf, telem = engine.recognize_handwritten_crop(sample, context_hint="customer_name")
        assert txt == "R. RAVI"
        assert conf == pytest.approx(0.84)
        assert telem["outcome"] == "cpu_neural_pipeline"

        # Mobile / PAN / Aadhaar disambiguation continues to work when cand_conf >= 0.55
        for hint, raw_txt, expected in (
            ("mobile_number", "98850-22377", "9885022377"),
            ("pan_card", "ABCDE1234F", "ABCDE1234F"),
            ("aadhaar_uid", "4068 2159 9617", "406821599617"),
        ):
            fake_slot_crnn = MagicMock(return_value=([(raw_txt, 0.82)], None))
            with patch.object(engine, "_init_trocr_model", return_value=False), patch.object(
                engine, "_get_crnn_recognizer", return_value=fake_slot_crnn
            ):
                out_txt, out_conf, _ = engine.recognize_handwritten_crop(sample, context_hint=hint)
            assert out_txt == expected
            assert out_conf >= 0.82

    def test_htr_engine_never_returns_context_hint_on_low_conf_rapidocr_and_allows_vlm_fallback(self):
        """Regression: HTR engine below 0.70 must reach resident VLM if available or reject as [ILLEGIBLE]."""
        htr = HandwritingRecognitionEngine(enable_vlm=False)
        sample = np.ones((45, 220, 3), dtype=np.uint8) * 255
        cv2.line(sample, (20, 20), (190, 28), (20, 20, 20), 2)

        low_line = OCRLine(text="Mermra", confidence=0.42, bbox=BoundingBox(x1=0, y1=0, x2=100, y2=30))
        mock_page_res = SimpleNamespace(lines=[low_line])
        fake_raw_eng = SimpleNamespace(text_recognizer=lambda _imgs: ([("Mermra", 0.42)], None))

        with patch.object(htr.trocr_engine, "_init_trocr_model", return_value=False), patch.object(
            htr.trocr_engine, "_get_crnn_recognizer", return_value=lambda _imgs: ([("Mermra", 0.4452)], None)
        ), patch.object(htr.ocr_engine, "_get_engine", return_value=fake_raw_eng), patch.object(
            htr.ocr_engine, "extract_text", return_value=mock_page_res
        ):
            txt, conf = htr.transcribe_handwritten_crop(sample, context_hint="customer_name", effective_dpi=72.0)

        assert txt == "[ILLEGIBLE]"
        assert txt != "customer_name"
        assert conf == pytest.approx(0.25)

        # Resident VLM path should be reached when enabled and initialized instead of returning hint at 0.72
        htr_vlm = HandwritingRecognitionEngine(enable_vlm=True)
        fake_vlm = SimpleNamespace(
            _is_initialized=True,
            model=object(),
            transcribe_handwriting_line=MagicMock(return_value=("KOTLA RAMESH", 0.94)),
        )
        with patch.object(htr_vlm.trocr_engine, "_init_trocr_model", return_value=False), patch.object(
            htr_vlm.trocr_engine, "_get_crnn_recognizer", return_value=lambda _imgs: ([("Mermra", 0.4452)], None)
        ), patch.object(htr_vlm.ocr_engine, "_get_engine", return_value=fake_raw_eng), patch.object(
            htr_vlm.ocr_engine, "extract_text", return_value=mock_page_res
        ), patch.object(htr_vlm, "_get_vlm_engine", return_value=fake_vlm):
            v_txt, v_conf = htr_vlm.transcribe_handwritten_crop(sample, context_hint="customer_name", effective_dpi=72.0)

        fake_vlm.transcribe_handwriting_line.assert_called_once()
        assert v_txt == "KOTLA RAMESH"
        assert v_conf == pytest.approx(0.94)

    def test_egm_route_crop_never_emits_field_label_as_handwriting(self, tmp_path):
        """Downstream: EGM htr_engine route must never emit region.field_label as extracted document text."""
        htr = HandwritingRecognitionEngine(enable_vlm=False)
        egm = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path, enable_native=False, htr_engine=htr)

        crop = np.ones((45, 220, 3), dtype=np.uint8) * 255
        cv2.line(crop, (20, 20), (190, 28), (20, 20, 20), 2)
        region = EGMRegion(
            region_id="reg_cust_01",
            region_type=EGMRegionType.HANDWRITTEN_FIELD,
            field_label="customer_name",
            page_number=1,
            bbox=EGMBoundingBox(
                x1_norm=100.0, y1_norm=200.0, x2_norm=500.0, y2_norm=240.0,
                x1_pixel=100, y1_pixel=200, x2_pixel=320, y2_pixel=245,
                width=220, height=45,
            ),
            target_engine="htr_engine",
        )

        low_line = OCRLine(text="Mermra", confidence=0.45, bbox=BoundingBox(x1=0, y1=0, x2=100, y2=30))
        fake_raw_eng = SimpleNamespace(text_recognizer=lambda _imgs: ([("Mermra", 0.45)], None))
        with patch.object(htr.trocr_engine, "_init_trocr_model", return_value=False), patch.object(
            htr.trocr_engine, "_get_crnn_recognizer", return_value=lambda _imgs: ([("Mermra", 0.4452)], None)
        ), patch.object(htr.ocr_engine, "_get_engine", return_value=fake_raw_eng), patch.object(
            htr.ocr_engine, "extract_text", return_value=SimpleNamespace(lines=[low_line])
        ):
            field = egm.route_crop_and_extract(crop, region, doc_id="doc_stage3b_hint_check")

        assert field.field_name == "customer_name"
        assert field.extracted_value != "customer_name"
        assert field.extracted_value == "[ILLEGIBLE]"
        assert field.confidence == pytest.approx(0.25)


# ==============================================================================
# 3. Spatial Key-Value Association Engine Tests
# ==============================================================================

class TestSpatialKeyValueAssociationEngine:

    def setup_method(self):
        self.engine = SpatialKeyValueAssociationEngine()

    def test_inline_delimiter_extraction(self):
        """Tests 'Label: Value' inline splitting with delimiter stripping."""
        line = OCRLine(
            text="Customer Name: Rajesh Kumar",
            confidence=0.98,
            bbox=BoundingBox(x1=50, y1=100, x2=350, y2=125)
        )
        
        associations = self.engine.extract_associations(
            lines=[line],
            page_width=1000,
            page_height=1400
        )
        
        assert "applicant_name" in associations
        assoc = associations["applicant_name"]
        assert assoc.value_text == "Rajesh Kumar"
        assert assoc.direction == "inline"
        assert assoc.confidence >= 0.85
        assert assoc.value_bbox is not None

    def test_horizontal_ray_casting_association(self):
        """Tests horizontal right-scan associating adjacent label and value boxes."""
        lbl_line = OCRLine(
            text="Date of Birth",
            confidence=0.95,
            bbox=BoundingBox(x1=50, y1=200, x2=150, y2=225)
        )
        val_line = OCRLine(
            text="15/08/1990",
            confidence=0.94,
            bbox=BoundingBox(x1=165, y1=202, x2=260, y2=224)
        )
        
        associations = self.engine.extract_associations(
            lines=[lbl_line, val_line],
            page_width=1000,
            page_height=1400
        )
        
        assert "date_of_birth" in associations
        assoc = associations["date_of_birth"]
        assert assoc.value_text == "15/08/1990"
        assert assoc.direction == "horizontal"
        assert assoc.association_score >= 0.70

    def test_vertical_stacked_ray_casting_association(self):
        """Tests vertical down-scan for stacked form layout."""
        lbl_line = OCRLine(
            text="Permanent Address",
            confidence=0.95,
            bbox=BoundingBox(x1=50, y1=300, x2=200, y2=325)
        )
        val_line = OCRLine(
            text="42 Anna Salai, Chennai",
            confidence=0.92,
            bbox=BoundingBox(x1=50, y1=335, x2=280, y2=360)
        )
        
        associations = self.engine.extract_associations(
            lines=[lbl_line, val_line],
            page_width=1000,
            page_height=1400
        )
        
        assert "address" in associations
        assoc = associations["address"]
        assert assoc.value_text == "42 Anna Salai, Chennai"
        assert assoc.direction == "vertical"

    def test_column_gutter_barrier_protection(self):
        """Rays must NOT cross multi-column gutters to associate values in adjacent columns."""
        # Create two distinct text columns: Col 1 at x=50..200, Col 2 at x=500..700
        col1_lines = [
            OCRLine(text="Customer Name", confidence=0.95, bbox=BoundingBox(x1=50, y1=100, x2=180, y2=125)),
            OCRLine(text="Applicant Details", confidence=0.95, bbox=BoundingBox(x1=50, y1=150, x2=180, y2=175)),
            OCRLine(text="General Notes", confidence=0.95, bbox=BoundingBox(x1=50, y1=200, x2=180, y2=225)),
        ]
        col2_lines = [
            OCRLine(text="Unrelated Item In Col 2", confidence=0.95, bbox=BoundingBox(x1=500, y1=100, x2=700, y2=125)),
            OCRLine(text="Col 2 Description", confidence=0.95, bbox=BoundingBox(x1=500, y1=150, x2=700, y2=175)),
            OCRLine(text="Col 2 Summary", confidence=0.95, bbox=BoundingBox(x1=500, y1=200, x2=700, y2=225)),
        ]
        
        all_col_lines = col1_lines + col2_lines
        gutters = self.engine._detect_column_gutters(all_col_lines, page_width=1000, page_height=1400)
        assert len(gutters) > 0, "Should detect vertical gutter between x=200 and x=500"
        
        # Verify gutter crosses check
        crosses = self.engine._crosses_column_gutter(180, 500, gutters)
        assert crosses is True, "Ray from Col 1 to Col 2 must be flagged as crossing gutter"

    def test_table_envelope_boundary_protection(self):
        """Rays must NOT cross between outside table and inside table."""
        table_bbox = (200.0, 100.0, 600.0, 400.0)
        table_mock = {"bbox": table_bbox}
        
        outside_box = (50.0, 150.0, 150.0, 175.0)
        inside_box = (250.0, 150.0, 350.0, 175.0)
        
        crosses = self.engine._crosses_table_boundary(outside_box, inside_box, [table_mock])
        assert crosses is True, "Ray from outside table to inside table must be blocked"

    def test_form_stoplist_rejection(self):
        """Header, titles, and boilerplate labels must NEVER be extracted as values."""
        assert self.engine._is_stoplist_label("BHARTI AIRTEL") is True
        assert self.engine._is_stoplist_label("Customer Relationship Form") is True
        assert self.engine._is_stoplist_label("Declaration") is True
        assert self.engine._is_stoplist_label("For Office Use Only") is True
        assert self.engine._is_stoplist_label("Rajesh Kumar") is False
        assert self.engine._is_stoplist_label("42 Anna Salai") is False

    def test_character_disambiguation_slot_healing(self):
        """Tests that OCR character confusions on PAN and Aadhaar are healed."""
        # Confused PAN 'ABCDE12O4F' (digit '0' read as letter 'O') -> 'ABCDE1204F'
        healed, conf = self.engine._disambiguate_field("identification_number", "ABCDE12O4F")
        assert healed == "ABCDE1204F"
        assert conf >= 0.85

        # Confused Mobile '98765O1234' (letter 'O' in place of '0') -> '9876501234'
        healed_mob, m_conf = self.engine._disambiguate_field("mobile_number", "98765O1234")
        assert healed_mob == "9876501234"


# ==============================================================================
# 4. Universal Document Extractor Integration Test
# ==============================================================================

class TestUniversalExtractorPhase1:

    def test_universal_extractor_includes_spatial_and_egm_telemetry(self):
        """Verifies UniversalDocumentExtractor returns spatial associations and honest EGM telemetry."""
        extractor = UniversalDocumentExtractor()
        
        # Create synthetic 1-page PDF bytes in memory
        import fitz
        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        page.insert_text((50, 100), "Customer Name: Suresh Raman", fontsize=12)
        page.insert_text((50, 150), "Mobile Number: 9840123456", fontsize=12)
        page.insert_text((50, 200), "Date of Birth: 22/04/1988", fontsize=12)
        pdf_bytes = doc.tobytes()
        doc.close()
        
        res = extractor.process(pdf_bytes, filename="synthetic_caf.pdf")

        # Hardened compliance (validation/unified_compliance_engine.py) returns 'needs_review'
        # when an Airtel CAF lacks Page 2 proof and required signature/stamp/PIN fields.
        assert res["status"] in ("completed", "partially_completed", "needs_review")
        assert "spatial_key_value_associations" in res
        assert "egm_visual_grounding" in res
        
        # Verify honest EGM telemetry
        egm_meta = res["egm_visual_grounding"]
        assert egm_meta["execution_mode"] in ("native_egm_nf4", "adaptive_visual_grounding_fallback")
        assert egm_meta["status"] in ("native_success", "adaptive_grounding_active")
        assert "overlay_paths" in egm_meta
        
        # Verify spatial associations captured fields
        spatial_assoc = res["spatial_key_value_associations"]
        assert "applicant_name" in spatial_assoc or "applicant_name" in res["extracted_data"]
