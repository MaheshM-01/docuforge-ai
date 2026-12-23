"""
DocuForge AI — Phase 2 Comprehensive Test Suite
===============================================
NVIDIA EGM-4B Grounding Expansion, Multi-Prompt Grounding,
Bounding-Box Localization, Evidence Cropping, Visual Overlays,
Cross-Page Form & Proof Reconciliation, and Honest Telemetry.
"""

import os
import pytest
import numpy as np
import cv2
from pathlib import Path

from extraction.egm_models import (
    EGMRegionType,
    EGMBoundingBox,
    EGMRegion,
    EGMExtractedField,
    EGMPageTelemetry,
    EGMExecutionResult
)
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from extraction.cross_page_reconciliation import (
    CrossPageReconciliationEngine,
    CrossPageReconciliationResult,
    CrossPageFieldMatch
)
from extraction.universal_extractor import UniversalDocumentExtractor


class TestEGMPhase2CheckpointAndTelemetry:
    """Verifies checkpoint audit, honest telemetry, and GPU safety."""

    def test_checkpoint_audit_detects_missing_safetensors(self):
        """Validates that missing weight files (9.65GB) are honestly flagged as fallback."""
        engine = NVIDIAEGM4BVisualGroundingEngine(model_id="nonexistent/model")
        engine._ensure_model_loaded()

        assert engine._is_native_model_loaded is False
        assert engine._checkpoint_loaded is False
        assert engine._has_safetensors is False
        assert len(engine._loaded_weight_files) == 0
        assert "9.65GB" in engine._fallback_reason or "Safetensors" in engine._fallback_reason

    def test_honest_telemetry_fields(self):
        """Verifies every page telemetry object contains all required Phase 2 telemetry fields."""
        engine = NVIDIAEGM4BVisualGroundingEngine(model_id="nvidia/EGM-4B", enable_native=False)
        img = np.ones((800, 600, 3), dtype=np.uint8) * 255

        regions, telem = engine.ground_document_page(
            image_bgr=img,
            page_num=1,
            doc_id="test_telem_doc"
        )

        assert telem.model_name == "nvidia/EGM-4B"
        assert telem.checkpoint_loaded is False
        assert telem.is_native_model_loaded is False
        assert telem.execution_mode == "adaptive_visual_grounding_fallback"
        assert telem.device in ("cuda:0", "cpu")
        assert telem.parameter_count == 4000000000
        assert isinstance(telem.loaded_weight_files, list)
        assert telem.gpu_memory_before_mb >= 0.0
        assert telem.gpu_memory_after_mb >= 0.0
        assert telem.cpu_memory_usage_mb >= 0.0
        assert telem.inference_invoked is True
        assert telem.inference_status == "adaptive_visual_grounding_fallback"
        # Never placeholder string as raw output
        assert telem.raw_model_output is None or not telem.raw_model_output.startswith("NVIDIA EGM-4B")
        assert telem.crop_generation_status in ("all_crops_valid", "partial", "failed")
        assert telem.processing_time_ms >= 0.0


class TestMultiPromptGroundingAndBBoxValidation:
    """Verifies multi-prompt configuration and strict bounding box validation."""

    @pytest.fixture
    def engine(self, tmp_path):
        return NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "phase2_egm")

    def test_multi_prompt_library_keys(self, engine):
        """Ensures all required prompt categories are defined."""
        prompts = engine.GROUNDING_PROMPTS
        assert "master_document" in prompts
        assert "applicant_identity" in prompts
        assert "statutory_proofs" in prompts
        assert "contact_and_address" in prompts
        assert "endorsements" in prompts
        assert "structural" in prompts

    def test_bbox_normalization_and_pixel_conversion(self, engine):
        """Verifies 0-1000 scale normalization converts correctly to pixel bounds."""
        img_w, img_h = 1200, 1600
        # Box from (100, 200) to (400, 600) on 0-1000 scale
        bbox = engine.normalize_and_validate_bbox(
            (100.0, 200.0, 400.0, 600.0),
            img_w=img_w,
            img_h=img_h,
            region_type=EGMRegionType.APPLICANT_NAME
        )
        assert bbox is not None
        assert bbox.is_valid is True
        assert bbox.x1_pixel == 120  # 10% of 1200
        assert bbox.y1_pixel == 320  # 20% of 1600
        assert bbox.x2_pixel == 480  # 40% of 1200
        assert bbox.y2_pixel == 960  # 60% of 1600
        assert bbox.width == 360
        assert bbox.height == 640
        assert bbox.aspect_ratio == round(360 / 640, 2)
        assert bbox.localization_confidence >= 0.80

    def test_rejection_of_inverted_and_zero_area_boxes(self, engine):
        """Strictly rejects zero-width, inverted, or empty coordinates."""
        # Inverted X
        inv_x = engine.normalize_and_validate_bbox((500, 100, 200, 300), 1000, 1000)
        assert inv_x is None

        # Zero width (x1 == x2)
        zero_w = engine.normalize_and_validate_bbox((200, 100, 200, 300), 1000, 1000)
        assert zero_w is None

        # Tiny noise (< 8px)
        tiny = engine.normalize_and_validate_bbox((10, 10, 12, 12), 1000, 1000)
        assert tiny is None

    def test_rejection_of_oversized_boxes(self, engine):
        """Rejects boxes covering > 92% of page area unless region is TABLE."""
        # Non-table covering 95% of page (marked invalid with reason)
        oversized_name = engine.normalize_and_validate_bbox((10, 10, 990, 990), 1000, 1000, region_type=EGMRegionType.APPLICANT_NAME)
        assert oversized_name is not None
        assert oversized_name.is_valid is False
        assert oversized_name.rejection_reason == "oversized_covers_entire_page"

        # Table covering large area is permitted
        table_box = engine.normalize_and_validate_bbox((10, 10, 990, 990), 1000, 1000, region_type=EGMRegionType.TABLE)
        assert table_box is not None
        assert table_box.is_valid is True


class TestCropIntegrityAndVisualOverlays:
    """Verifies physical PNG crop creation, integrity checks, and overlay rendering."""

    @pytest.fixture
    def engine(self, tmp_path):
        return NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "phase2_egm")

    def test_physical_png_crop_generation_and_integrity(self, engine):
        """Verifies physical crop is created on disk, has non-zero size, and can be read back."""
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        # Draw a white rectangle in center
        cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), -1)

        bbox = EGMBoundingBox(
            x1_norm=250.0, y1_norm=250.0, x2_norm=750.0, y2_norm=750.0,
            x1_pixel=100, y1_pixel=100, x2_pixel=300, y2_pixel=300,
            width=200, height=200
        )

        crop_arr, crop_path = engine.crop_region(
            image_bgr=img,
            bbox=bbox,
            doc_id="test_doc_crops",
            page_num=1,
            region_id="reg_test_01"
        )

        assert crop_arr is not None
        assert crop_path is not None
        assert os.path.exists(crop_path)
        assert os.path.getsize(crop_path) > 0

        # Read back with cv2 to verify image format integrity
        read_back = cv2.imread(crop_path)
        assert read_back is not None
        assert read_back.shape[0] > 0
        assert read_back.shape[1] > 0

    def test_annotated_page_overlay_generation(self, engine):
        """Verifies visual overlay image is saved with bounding box badge annotations."""
        img = np.ones((600, 800, 3), dtype=np.uint8) * 240
        bbox = EGMBoundingBox(
            x1_norm=100.0, y1_norm=100.0, x2_norm=400.0, y2_norm=250.0,
            x1_pixel=80, y1_pixel=60, x2_pixel=320, y2_pixel=150,
            width=240, height=90
        )
        region = EGMRegion(
            region_id="reg_name_01",
            region_type=EGMRegionType.APPLICANT_NAME,
            field_label="applicant_name",
            page_number=1,
            bbox=bbox,
            confidence=0.96
        )

        overlay_path = engine.generate_annotated_page_overlay(
            image_bgr=img,
            regions=[region],
            doc_id="test_overlay_doc",
            page_num=1
        )

        assert overlay_path is not None
        assert os.path.exists(overlay_path)
        assert os.path.getsize(overlay_path) > 0
        read_overlay = cv2.imread(overlay_path)
        assert read_overlay is not None
        assert read_overlay.shape[:2] == (600, 800)


class TestCrossPageReconciliationEngine:
    """Verifies cross-page identity, proof, and defect reconciliation."""

    def setup_method(self):
        self.recon = CrossPageReconciliationEngine()

    def test_successful_reconciliation(self):
        """Reconciles matching form and proof with high confidence."""
        form_data = {
            "customer_name": "Suresh Raman",
            "proof_id_number": "995812343318",
            "pincode": "500029"
        }
        proof_data = {
            "is_attached_proof_present": True,
            "proof_category": "aadhaar_card",
            "cardholder_name": "Suresh Raman",
            "proof_id_number": "XXXX-XXXX-3318",
            "pincode": "500029"
        }

        res = self.recon.reconcile_document(
            document_id="doc_sync_01",
            form_data=form_data,
            proof_data=proof_data,
            total_pages=2
        )

        assert res.reconciliation_decision == "VERIFIED"
        assert res.requires_manual_review is False
        assert res.reconciliation_score >= 85.0
        assert "customer_name" in res.field_matches
        assert res.field_matches["customer_name"].match_status == "EXACT_MATCH"
        assert res.field_matches["identification_number"].match_status == "MASKED_MATCH"
        assert len(res.defects_detected) == 0

    def test_missing_proof_attachment_defect(self):
        """Flags missing proof attachment as defect requiring manual review."""
        form_data = {"customer_name": "Rajesh Kumar", "pincode": "500001"}
        proof_data = {
            "is_attached_proof_present": False,
            "proof_category": "identity_attachment"
        }

        res = self.recon.reconcile_document(
            document_id="doc_missing_proof",
            form_data=form_data,
            proof_data=proof_data,
            total_pages=2
        )

        assert res.reconciliation_decision == "MANUAL_REVIEW_REQUIRED"
        assert res.requires_manual_review is True
        assert any("MISSING_ATTACHMENT" in d for d in res.defects_detected)

    def test_mismatched_identity_defect(self):
        """Detects identity mismatch between form applicant and proof cardholder."""
        form_data = {
            "customer_name": "Anil Sharma",
            "proof_id_number": "995812343318"
        }
        proof_data = {
            "is_attached_proof_present": True,
            "proof_category": "aadhaar_card",
            "cardholder_name": "Pooja Reddy",  # Different identity
            "proof_id_number": "XXXX-XXXX-3318"
        }

        res = self.recon.reconcile_document(
            document_id="doc_mismatch_id",
            form_data=form_data,
            proof_data=proof_data,
            total_pages=2
        )

        assert res.reconciliation_decision == "MANUAL_REVIEW_REQUIRED"
        assert any("MISMATCHED_IDENTITY" in d for d in res.defects_detected)
        assert res.field_matches["customer_name"].match_status == "MISMATCH"


class TestUniversalExtractorPhase2Integration:
    """Verifies end-to-end integration of Phase 2 EGM grounding into UniversalDocumentExtractor."""

    def test_universal_extractor_returns_phase2_telemetry(self):
        """Tests that UniversalDocumentExtractor returns Phase 2 fields."""
        extractor = UniversalDocumentExtractor()

        import fitz
        doc = fitz.open()
        p1 = doc.new_page(width=600, height=800)
        p1.insert_text((50, 100), "Applicant Name: Vikramaditya Singh", fontsize=12)
        p1.insert_text((50, 150), "Mobile Number: 9840123456", fontsize=12)
        p2 = doc.new_page(width=600, height=800)
        p2.insert_text((50, 100), "Aadhaar Card: 995812345678", fontsize=12)
        p2.insert_text((50, 150), "Name: Vikramaditya Singh", fontsize=12)
        pdf_bytes = doc.tobytes()
        doc.close()

        res = extractor.process(pdf_bytes, filename="phase2_test.pdf")

        assert "egm_visual_grounding" in res
        egm_meta = res["egm_visual_grounding"]
        assert egm_meta["model"] in ("nvidia/EGM-4B", "models/EGM-4B")
        assert egm_meta["execution_mode"] in ("native_egm_nf4", "adaptive_visual_grounding_fallback")
        assert "overlay_paths" in egm_meta
        assert "cross_page_reconciliation" in egm_meta
