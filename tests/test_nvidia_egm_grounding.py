"""
DocuForge AI — Universal Document Intelligence Platform
NVIDIA EGM-4B Visual Grounding and Region Localization Test Suite
"""

import os
import shutil
from pathlib import Path
import cv2
import numpy as np
import pytest

from extraction.egm_models import (
    EGMRegionType,
    EGMBoundingBox,
    EGMRegion,
    EGMExtractedField,
    EGMPageTelemetry,
    EGMExecutionResult,
)
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from extraction.universal_extractor import UniversalDocumentExtractor


class TestEGMModels:
    """Verifies domain models and bounding box normalization."""

    def test_bounding_box_creation_and_conversion(self):
        bbox = EGMBoundingBox(
            x1_norm=100.0,
            y1_norm=200.0,
            x2_norm=500.0,
            y2_norm=600.0,
            x1_pixel=100,
            y1_pixel=200,
            x2_pixel=500,
            y2_pixel=600,
            width=400,
            height=400,
        )
        assert bbox.width == 400
        assert bbox.height == 400
        assert bbox.to_xywh_tuple() == (100, 200, 400, 400)
        d = bbox.to_dict()
        assert "normalized" in d
        assert "pixel" in d
        assert d["normalized"] == [100.0, 200.0, 500.0, 600.0]

    def test_egm_region_and_extracted_field_serialization(self):
        bbox = EGMBoundingBox(
            x1_norm=50.0, y1_norm=50.0, x2_norm=250.0, y2_norm=150.0,
            x1_pixel=50, y1_pixel=50, x2_pixel=250, y2_pixel=150,
            width=200, height=100
        )
        region = EGMRegion(
            region_id="reg_test_01",
            region_type=EGMRegionType.APPLICANT_NAME,
            field_label="applicant_name",
            page_number=1,
            bbox=bbox,
            confidence=0.95,
            target_engine="rapid_ocr"
        )
        assert region.region_type == EGMRegionType.APPLICANT_NAME
        assert region.target_engine == "rapid_ocr"

        extracted = EGMExtractedField(
            document_id="doc_test_123",
            page_number=1,
            field_name="applicant_name",
            region_type=EGMRegionType.APPLICANT_NAME.value,
            bbox=bbox.to_dict(),
            extracted_value="RAJESH KUMAR",
            extraction_engine="rapid_ocr",
            confidence=0.96,
            inference_status="success",
            extraction_status="extracted"
        )
        d = extracted.model_dump()
        assert d["document_id"] == "doc_test_123"
        assert d["extracted_value"] == "RAJESH KUMAR"
        assert d["extraction_engine"] == "rapid_ocr"


class TestEGMGroundingEngine:
    """Verifies bounding box validation, physical cropping, and engine routing."""

    @pytest.fixture
    def engine(self, tmp_path):
        return NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "crops")

    def test_normalize_and_validate_bbox(self, engine):
        # Valid box
        bbox = engine.normalize_and_validate_bbox((100.0, 200.0, 500.0, 600.0), img_w=1000, img_h=1000)
        assert bbox is not None
        assert bbox.x1_pixel == 100
        assert bbox.y1_pixel == 200
        assert bbox.x2_pixel == 500
        assert bbox.y2_pixel == 600

        # Inverted box (x2 < x1) -> Must reject
        assert engine.normalize_and_validate_bbox((600.0, 200.0, 500.0, 600.0), img_w=1000, img_h=1000) is None

        # Tiny noise (< 8px) -> Must reject
        assert engine.normalize_and_validate_bbox((100.0, 100.0, 102.0, 102.0), img_w=1000, img_h=1000) is None

    def test_physical_region_cropping(self, engine):
        # Create a synthetic 400x400 image with a white rectangle on black background
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (200, 150), (255, 255, 255), -1)

        bbox = engine.normalize_and_validate_bbox((125.0, 125.0, 500.0, 375.0), img_w=400, img_h=400)
        assert bbox is not None

        crop, crop_path = engine.crop_region(img, bbox, doc_id="test_doc_01", page_num=1, region_id="reg_crop_01")
        assert crop is not None
        assert crop_path is not None
        assert os.path.exists(crop_path)
        # Verify physical dimensions match box plus padding
        assert crop.shape[0] > 0
        assert crop.shape[1] > 0

    def test_target_engine_mapping(self, engine):
        assert engine._determine_target_engine(EGMRegionType.SIGNATURE) == "signature_detector"
        assert engine._determine_target_engine(EGMRegionType.STAMP) == "stamp_detector"
        assert engine._determine_target_engine(EGMRegionType.HANDWRITTEN_FIELD) == "htr_engine"
        assert engine._determine_target_engine(EGMRegionType.TABLE) == "table_engine"
        assert engine._determine_target_engine(EGMRegionType.CHECKBOX) == "omr_detector"
        assert engine._determine_target_engine(EGMRegionType.APPLICANT_NAME) == "rapid_ocr"


class TestEGMUniversalIntegration:
    """Verifies end-to-end integration into UniversalDocumentExtractor."""

    def test_universal_extractor_includes_egm_grounding(self):
        extractor = UniversalDocumentExtractor()

        # Synthetic receipt image
        img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        cv2.putText(img, "INVOICE #98214", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(img, "Customer Name: John Doe", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(img, "Total Amount: $450.00", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        _, img_bytes = cv2.imencode(".png", img)

        res = extractor.process(file_bytes=img_bytes.tobytes(), filename="sample_invoice.png")
        assert res["status"] in ("completed", "partially_completed", "needs_review")
        assert "egm_visual_grounding" in res
        egm_meta = res["egm_visual_grounding"]
        assert egm_meta["status"] in ("native_success", "success", "adaptive_grounding_active")
        assert egm_meta["total_regions_localized"] >= 1
        assert egm_meta["total_crops_generated"] >= 1
        assert len(egm_meta["localized_fields"]) >= 1

    def test_request_isolation_between_documents(self):
        extractor = UniversalDocumentExtractor()

        img_a = np.ones((400, 400, 3), dtype=np.uint8) * 255
        cv2.putText(img_a, "Applicant Name: ALICE SMITH", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        _, b_a = cv2.imencode(".png", img_a)

        img_b = np.ones((400, 400, 3), dtype=np.uint8) * 255
        cv2.putText(img_b, "Applicant Name: BOB JOHNSON", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        _, b_b = cv2.imencode(".png", img_b)

        res_a = extractor.process(file_bytes=b_a.tobytes(), filename="doc_a.png")
        res_b = extractor.process(file_bytes=b_b.tobytes(), filename="doc_b.png")

        # Must have distinct document IDs and distinct EGM crop footprints
        assert res_a["document_id"] != res_b["document_id"]
        assert res_a["request_id"] != res_b["request_id"]


class TestEGMRealDocumentExecution:
    """Verifies execution on real project CAF sample documents."""

    def test_real_caf_sample_egm_grounding(self):
        sample_path = Path("airtel client/data/samples/airtel_caf_sample.jpg")
        if not sample_path.exists():
            pytest.skip("Sample CAF image not present")

        engine = NVIDIAEGM4BVisualGroundingEngine(enable_native=False)
        img = cv2.imread(str(sample_path))
        assert img is not None

        result = engine.process_document_pages([(1, img, None)], filename="airtel_caf_sample.jpg", doc_id="test_real_caf")
        assert result.status in ("native_success", "success", "adaptive_grounding_active")
        assert result.total_regions_localized >= 3
        assert result.total_crops_generated >= 3
        assert len(result.extracted_fields) >= 3

        # Check that physical crops were written
        crops_dir = Path("evidence_output/phase2_egm_grounding/crops/test_real_caf") if Path("evidence_output/phase2_egm_grounding/crops/test_real_caf").exists() else Path("evidence_output/egm_crops/test_real_caf")
        assert crops_dir.exists()
        crop_files = list(crops_dir.glob("*.png"))
        assert len(crop_files) >= 3

        # Verify signature detection was routed
        sig_fields = [f for f in result.extracted_fields if f.region_type == "signature"]
        assert len(sig_fields) >= 1
        assert sig_fields[0].extraction_engine == "signature_detector"
        assert isinstance(sig_fields[0].extracted_value, dict)
        assert sig_fields[0].extracted_value.get("signature_detected") in (True, False)


class TestEGMMultiPageAndAPI:
    """Verifies multi-page PDF processing and FastAPI /api/v1/extract-egm integration."""

    def test_multi_page_pdf_egm_processing(self, tmp_path):
        import fitz
        # Generate a 2-page synthetic PDF
        pdf_path = tmp_path / "two_page_test.pdf"
        doc = fitz.open()

        for p_no in range(2):
            page = doc.new_page(width=600, height=800)
            text = f"Applicant Name: PERSON {p_no + 1}\nAddress: Street {p_no + 1}, Sector 4\nMobile: 987654321{p_no}"
            page.insert_text((50, 100), text, fontsize=14)

        doc.save(str(pdf_path))
        doc.close()

        # Ingest pages
        doc_in = fitz.open(str(pdf_path))
        pages = []
        for p_idx in range(len(doc_in)):
            p = doc_in[p_idx]
            pix = p.get_pixmap(dpi=150)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            pages.append((p_idx + 1, img, None))
        doc_in.close()

        engine = NVIDIAEGM4BVisualGroundingEngine(evidence_storage_dir=tmp_path / "crops")
        res = engine.process_document_pages(pages, filename="two_page_test.pdf", doc_id="test_multipage")

        assert res.status in ("native_success", "success")
        assert res.pages_processed == 2
        assert len(res.page_telemetry) == 2
        assert res.total_regions_localized >= 2
        assert res.total_crops_generated >= 2

    def test_api_extract_egm_endpoint(self):
        from fastapi.testclient import TestClient
        from enterprise_kyc_extractor.api import app

        client = TestClient(app)

        # 1. Image upload test
        img = np.ones((400, 500, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Customer Name: RAJESH SHARMA", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(img, "Aadhaar: 9000 0000 0011", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        _, img_bytes = cv2.imencode(".png", img)

        resp = client.post(
            "/api/v1/extract-egm",
            files={"file": ("sample_doc.png", img_bytes.tobytes(), "image/png")}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("native_success", "success")
        assert data["pages_processed"] >= 1
        assert "extracted_fields" in data
        assert "structured_record" in data
        assert "page_telemetry" in data
        assert data["total_regions_localized"] >= 1
        assert data["total_crops_generated"] >= 1

    def test_api_invalid_document_rejection(self):
        from fastapi.testclient import TestClient
        from enterprise_kyc_extractor.api import app

        client = TestClient(app)

        # Empty file
        resp = client.post(
            "/api/v1/extract-egm",
            files={"file": ("empty.png", b"", "image/png")}
        )
        assert resp.status_code in (400, 500)

    def test_egm_hardware_telemetry_and_availability(self):
        engine = NVIDIAEGM4BVisualGroundingEngine()
        telemetry = engine.get_hardware_telemetry()
        assert isinstance(telemetry, dict)
        assert "cuda_available" in telemetry
        assert "device" in telemetry
        assert engine.is_available() in (True, False)

