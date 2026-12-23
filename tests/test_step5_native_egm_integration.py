"""
DocuForge AI — Step 5: Native NVIDIA EGM-4B Production Engine Integration Test Suite
=====================================================================================
Validates end-to-end integration of native NVIDIA EGM-4B with BitsAndBytes NF4 4-bit
quantization, lazy singleton lifecycle, multi-prompt grounding, coordinate parsing,
physical PNG cropping, downstream OCR/HTR/signature/stamp routing, and Universal Extractor.
"""

import os
import sys
import time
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
from extraction.universal_extractor import UniversalDocumentExtractor


class TestStep5NativeEGMLoadingAndLifecycle:
    """Validates 4-bit NF4 checkpoint loading, singleton management, and memory safety."""

    def test_native_egm_loading_and_telemetry(self):
        """Verifies native model loads from models/EGM-4B in 4-bit NF4 precision."""
        engine = NVIDIAEGM4BVisualGroundingEngine(model_id="models/EGM-4B")
        loaded = engine._ensure_model_loaded()

        assert loaded is True
        assert engine._is_loaded is True
        assert engine._checkpoint_loaded is True
        assert engine._has_safetensors is True
        assert len(engine._loaded_weight_files) >= 2
        assert "model-00001-of-00002.safetensors" in engine._loaded_weight_files
        assert "model-00002-of-00002.safetensors" in engine._loaded_weight_files

        # When running on CUDA RTX 5050 GPU
        if engine.is_available():
            assert engine._is_native_model_loaded is True
            assert engine._quantization == "bitsandbytes_nf4"
            assert engine._hardware_status == "nvidia_egm_4b_native_gpu_nf4"
            assert engine._model is not None
            assert engine._processor is not None

            # Verify hardware telemetry
            telem = engine.get_hardware_telemetry()
            assert telem["cuda_available"] is True
            assert telem["quantization"] == "bitsandbytes_nf4"
            assert telem["allocated_vram_mb"] > 0

    def test_singleton_lifecycle_prevents_duplicate_allocation(self):
        """Verifies multiple engine instances share the exact same model and processor in VRAM."""
        engine1 = NVIDIAEGM4BVisualGroundingEngine(model_id="models/EGM-4B")
        engine1._ensure_model_loaded()

        engine2 = NVIDIAEGM4BVisualGroundingEngine(model_id="models/EGM-4B")
        engine2._ensure_model_loaded()

        if engine1.is_available():
            # Both instances must reference the exact same memory objects
            assert engine1._model is engine2._model
            assert engine1._processor is engine2._processor
            assert engine1._quantization == engine2._quantization == "bitsandbytes_nf4"
            assert engine2._is_native_model_loaded is True


class TestUniversalCoordinateParser:
    """Validates multi-format coordinate parsing from raw model outputs."""

    def test_parse_json_bbox_2d(self):
        """Parses JSON output with <think> tag and bbox_2d array."""
        raw_output = (
            "To identify the applicant photograph, find the portrait photo box.\n"
            "</think>\n\n"
            "```json\n"
            "[\n"
            '  {"bbox_2d": [698, 130, 912, 444], "label": "the applicant photograph in the image"}\n'
            "]\n"
            "```"
        )
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_output)
        assert len(parsed) >= 1
        label, coords = parsed[0]
        assert coords == [698.0, 130.0, 912.0, 444.0]

    def test_parse_xml_tagged_boxes(self):
        """Parses legacy or custom XML tagged bounding box format."""
        raw_output = "<signature>[71, 647, 444, 872]</signature>"
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_output)
        assert len(parsed) == 1
        tag, coords = parsed[0]
        assert tag == "signature"
        assert coords == [71.0, 647.0, 444.0, 872.0]

    def test_parse_raw_bracketed_coordinates(self):
        """Parses raw bracketed 4-tuple following reasoning chain."""
        raw_output = "After analyzing the stamp seal:\n</think>\n[622, 636, 865, 901]"
        parsed = NVIDIAEGM4BVisualGroundingEngine.parse_grounding_output(raw_output)
        assert len(parsed) >= 1
        assert parsed[0][1] == [622.0, 636.0, 865.0, 901.0]


class TestNativeEGMGroundingAndCropIntegrity:
    """Validates real visual grounding, PNG cropping, and visual overlays on test image."""

    @pytest.fixture
    def test_image(self):
        sample_path = Path("models/EGM-4B/test_grounding_sample.png")
        if sample_path.exists():
            return cv2.imread(str(sample_path))
        img = np.ones((480, 640, 3), dtype=np.uint8) * 240
        cv2.rectangle(img, (450, 60), (580, 210), (180, 180, 250), -1)
        cv2.putText(img, "PHOTO", (470, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        cv2.rectangle(img, (50, 320), (280, 420), (255, 255, 255), -1)
        cv2.putText(img, "SIGNATURE", (70, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 150), 2)
        cv2.circle(img, (475, 370), 55, (0, 100, 255), 2)
        cv2.putText(img, "STAMP", (445, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)
        return img

    def test_grounding_generates_valid_crops_and_overlay(self, test_image, tmp_path):
        """Tests that grounding produces valid bounding boxes, physical PNG crops, and overlay."""
        engine = NVIDIAEGM4BVisualGroundingEngine(
            model_id="models/EGM-4B",
            evidence_storage_dir=tmp_path / "step5_evidence"
        )
        regions, telem = engine.ground_document_page(
            image_bgr=test_image,
            page_num=1,
            doc_id="test_step5_page"
        )

        assert len(regions) > 0
        assert telem.regions_detected_count == len(regions)
        assert telem.crops_generated_count > 0
        assert telem.crop_generation_status in ("all_crops_valid", "partial")

        # Check physical crops on disk
        for r in regions:
            assert r.bbox.is_valid is True
            assert r.crop_path is not None
            assert os.path.exists(r.crop_path)
            assert os.path.getsize(r.crop_path) > 0
            # Read back crop image
            crop_img = cv2.imread(r.crop_path)
            assert crop_img is not None
            assert crop_img.shape[0] > 0
            assert crop_img.shape[1] > 0

        # Check visual overlay
        assert telem.overlay_path is not None
        assert os.path.exists(telem.overlay_path)
        assert os.path.getsize(telem.overlay_path) > 0

        # Verify telemetry mode
        if engine._is_native_model_loaded:
            assert telem.execution_mode == "native_egm_nf4"
            assert telem.quantization == "bitsandbytes_nf4"
            assert telem.is_native_model_loaded is True
            assert telem.inference_status == "native_inference"


class TestDownstreamCropRouting:
    """Validates specialized routing of physical image crops to downstream engines."""

    def test_route_crop_to_signature_detector(self, tmp_path):
        """Verifies signature crop dispatches to SignatureDetector."""
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "route_evidence")
        sig_crop = np.ones((80, 200, 3), dtype=np.uint8) * 255
        cv2.line(sig_crop, (20, 60), (60, 20), (0, 0, 120), 2)
        cv2.line(sig_crop, (60, 20), (120, 60), (0, 0, 120), 2)
        cv2.line(sig_crop, (120, 60), (180, 40), (0, 0, 120), 2)

        bbox = EGMBoundingBox(
            x1_norm=100.0, y1_norm=500.0, x2_norm=300.0, y2_norm=600.0,
            x1_pixel=50, y1_pixel=250, x2_pixel=150, y2_pixel=300,
            width=100, height=50
        )
        region = EGMRegion(
            region_id="reg_sig_01",
            region_type=EGMRegionType.SIGNATURE,
            field_label="signature",
            page_number=1,
            bbox=bbox,
            target_engine="signature_detector"
        )
        extracted = engine.route_crop_and_extract(sig_crop, region, doc_id="doc_route_sig")
        assert extracted.extraction_engine == "signature_detector"
        assert extracted.field_name == "signature"
        assert extracted.extracted_value is not None
        assert isinstance(extracted.extracted_value, dict)
        assert "detected" in extracted.extracted_value

    def test_route_crop_to_stamp_detector(self, tmp_path):
        """Verifies stamp crop dispatches to StampDetector."""
        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "route_evidence")
        stamp_crop = np.ones((120, 120, 3), dtype=np.uint8) * 255
        cv2.circle(stamp_crop, (60, 60), 40, (0, 0, 220), 2)

        bbox = EGMBoundingBox(
            x1_norm=600.0, y1_norm=600.0, x2_norm=800.0, y2_norm=800.0,
            x1_pixel=300, y1_pixel=300, x2_pixel=400, y2_pixel=400,
            width=100, height=100
        )
        region = EGMRegion(
            region_id="reg_stamp_01",
            region_type=EGMRegionType.STAMP,
            field_label="stamp",
            page_number=1,
            bbox=bbox,
            target_engine="stamp_detector"
        )
        extracted = engine.route_crop_and_extract(stamp_crop, region, doc_id="doc_route_stamp")
        assert extracted.extraction_engine == "stamp_detector"
        assert extracted.field_name == "stamp"
        assert extracted.extracted_value is not None


class TestUniversalExtractorStep5Integration:
    """Validates end-to-end integration into UniversalDocumentExtractor."""

    def test_universal_extractor_native_egm_telemetry(self):
        """Verifies UniversalDocumentExtractor exposes native EGM-4B execution telemetry."""
        extractor = UniversalDocumentExtractor()

        import fitz
        doc = fitz.open()
        p1 = doc.new_page(width=600, height=800)
        p1.insert_text((50, 100), "Applicant Full Name: Vikramaditya Singh", fontsize=14)
        p1.insert_text((50, 150), "Mobile Number: 9840123456", fontsize=12)
        p1.insert_text((50, 200), "Date of Birth: 15/08/1992", fontsize=12)
        p1.insert_text((50, 250), "Aadhaar Number: 995812345678", fontsize=12)
        pdf_bytes = doc.tobytes()
        doc.close()

        res = extractor.process(pdf_bytes, filename="test_native_step5.pdf")

        assert "egm_visual_grounding" in res
        egm_meta = res["egm_visual_grounding"]
        assert egm_meta["checkpoint_loaded"] is True
        assert len(egm_meta["loaded_weight_files"]) >= 2
        assert "overlay_paths" in egm_meta
        assert "cross_page_reconciliation" in egm_meta

        if extractor.egm_engine._is_native_model_loaded:
            assert egm_meta["is_native_model_loaded"] is True
            assert egm_meta["execution_mode"] == "native_egm_nf4"
            assert egm_meta["quantization"] == "bitsandbytes_nf4"
            assert egm_meta["status"] == "native_success"
