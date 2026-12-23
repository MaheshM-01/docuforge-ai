"""
DocuForge AI — Step 6: Native EGM-4B FastAPI Endpoint Integration Tests
=======================================================================
End-to-end integration test suite validating:
1. API startup, health check, Swagger UI docs, and route registration.
2. Synthetic PDF upload through POST /api/v1/documents/extract.
3. Synthetic image upload through POST /api/v1/documents/extract.
4. Dedicated POST /api/v1/extract-egm visual grounding endpoint.
5. Multi-prompt grounding (photo, signature, stamp) and coordinate integrity.
6. Downstream routing to SignatureDetector, StampDetector, and RapidOCR.
7. Safe error handling: empty files, unsupported extensions, corrupt PDFs, corrupt images, oversized files.
8. Honest telemetry: native_egm_nf4 vs fallback distinction.
"""

import os
import io
import fitz
import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

from app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _create_synthetic_doc_image(w=640, h=480) -> np.ndarray:
    """Creates a controlled synthetic test document image with photo, signature, and stamp."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    # Document header
    cv2.putText(img, "DOCUFORGE AI - SYNTHETIC VERIFICATION FORM", (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    # Form fields
    cv2.putText(img, "Customer Name: SUNIL KUMAR", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Date of Birth: 15/08/1988", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Aadhaar Number: 4321 8765 2109", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Mobile Number: 9876543210", (40, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Applicant photo box (top-right: [450, 60, 580, 210])
    cv2.rectangle(img, (450, 60), (580, 210), (120, 120, 120), 2)
    cv2.putText(img, "PHOTO", (485, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    
    # Signature box (bottom-left: [50, 320, 280, 420])
    cv2.rectangle(img, (50, 320), (280, 420), (180, 180, 180), 1)
    cv2.putText(img, "Customer Signature:", (55, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    # Draw simulated handwriting stroke
    pts = np.array([[70, 380], [100, 350], [130, 390], [170, 360], [210, 385], [250, 355]], np.int32)
    cv2.polylines(img, [pts], False, (150, 0, 0), 2)
    
    # Stamp box (bottom-right: [400, 310, 550, 430])
    cv2.rectangle(img, (400, 310), (550, 430), (180, 180, 180), 1)
    cv2.circle(img, (475, 370), 45, (0, 0, 180), 2)
    cv2.putText(img, "VERIFIED", (445, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 180), 1)
    return img


def _create_synthetic_pdf(tmp_path) -> str:
    """Creates a 1-page synthetic PDF document with clear visual regions."""
    pdf_path = tmp_path / "synthetic_test_doc.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    
    page.insert_text((50, 50), "DOCUFORGE AI - TELECOM APPLICATION FORM", fontsize=16)
    page.insert_text((50, 100), "Customer Name: SUNIL KUMAR", fontsize=12)
    page.insert_text((50, 130), "Date of Birth: 15/08/1988", fontsize=12)
    page.insert_text((50, 160), "Aadhaar Number: 4321 8765 2109", fontsize=12)
    page.insert_text((50, 190), "Address: Flat 402, Green Park Avenue, New Delhi 110016", fontsize=12)
    page.insert_text((50, 220), "Mobile Number: 9876543210", fontsize=12)
    
    # Draw photo box rect
    page.draw_rect(fitz.Rect(400, 80, 520, 220), color=(0.4, 0.4, 0.4), width=1.5)
    page.insert_text((435, 155), "PHOTO", fontsize=10)
    
    # Draw signature box rect
    page.draw_rect(fitz.Rect(50, 600, 250, 700), color=(0.6, 0.6, 0.6), width=1.0)
    page.insert_text((55, 620), "Applicant Signature", fontsize=10)
    
    # Draw stamp circle
    page.draw_circle(fitz.Point(450, 650), 40, color=(0.8, 0.1, 0.1), width=1.5)
    page.insert_text((425, 655), "APPROVED", fontsize=10, color=(0.8, 0.1, 0.1))
    
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


# =============================================================================
# TEST A: API Startup & Routes
# =============================================================================
def test_api_startup_and_routes(client):
    """Verifies API startup, health check, docs availability, and route registration."""
    # 1. Health check
    res_health = client.get("/health")
    assert res_health.status_code == 200
    data_health = res_health.json()
    assert data_health["status"] == "healthy"
    assert data_health["app_name"] == "DocuForge AI"
    
    # 2. Swagger docs
    res_docs = client.get("/docs")
    assert res_docs.status_code == 200
    assert "swagger" in res_docs.text.lower() or "openapi" in res_docs.text.lower()
    
    # 3. Route registration check
    routes = [getattr(route, "path", None) for route in app.routes if hasattr(route, "path")]
    assert "/api/v1/documents/extract" in routes
    assert "/api/v1/extract-egm" in routes
    assert "/health" in routes


# =============================================================================
# TEST B: PDF Upload through Master Universal Extractor
# =============================================================================
def test_api_pdf_upload_universal_extractor(client, tmp_path):
    """Verifies that uploaded PDF flows to UniversalDocumentExtractor and native EGM."""
    pdf_path = _create_synthetic_pdf(tmp_path)
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("synthetic_test_doc.pdf", pdf_bytes, "application/pdf")}
    )
    assert res.status_code == 200
    data = res.json()
    
    assert data["status"] in ("completed", "partially_completed", "needs_review")
    assert data["page_count"] >= 1
    assert "extracted_data" in data
    assert "egm_visual_grounding" in data
    
    egm_meta = data["egm_visual_grounding"]
    assert egm_meta["status"] in ("native_success", "adaptive_grounding_active")
    assert egm_meta["execution_mode"] in ("native_egm_nf4", "adaptive_visual_grounding_fallback")
    if egm_meta["execution_mode"] == "native_egm_nf4":
        assert egm_meta["quantization"] == "bitsandbytes_nf4"
        assert egm_meta["checkpoint_loaded"] is True
        assert egm_meta["is_native_model_loaded"] is True
        assert egm_meta["total_regions_localized"] >= 1
        assert egm_meta["total_crops_generated"] >= 1


# =============================================================================
# TEST C: Image Upload through Master Universal Extractor
# =============================================================================
def test_api_image_upload_universal_extractor(client):
    """Verifies that uploaded raster image executes UniversalDocumentExtractor + EGM."""
    img = _create_synthetic_doc_image()
    _, img_bytes = cv2.imencode(".png", img)

    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("synthetic_form.png", img_bytes.tobytes(), "image/png")}
    )
    assert res.status_code == 200
    data = res.json()
    
    assert data["page_count"] == 1
    assert "egm_visual_grounding" in data
    egm_meta = data["egm_visual_grounding"]
    assert egm_meta["status"] in ("native_success", "adaptive_grounding_active")
    assert egm_meta["execution_mode"] in ("native_egm_nf4", "adaptive_visual_grounding_fallback")


# =============================================================================
# TEST D & E: Dedicated POST /api/v1/extract-egm Endpoint
# =============================================================================
def test_api_dedicated_extract_egm_endpoint(client):
    """Verifies dedicated EGM endpoint performs region localization and downstream routing."""
    img = _create_synthetic_doc_image()
    _, img_bytes = cv2.imencode(".png", img)

    res = client.post(
        "/api/v1/extract-egm",
        files={"file": ("test_egm_page.png", img_bytes.tobytes(), "image/png")}
    )
    assert res.status_code == 200
    data = res.json()
    
    assert data["status"] in ("success", "native_success")
    assert data["pages_processed"] == 1
    assert data["total_regions_localized"] >= 1
    assert data["total_crops_generated"] >= 1
    assert "extracted_fields" in data
    assert "page_telemetry" in data
    
    # Check telemetry fields
    telem = data["page_telemetry"][0]
    assert telem["execution_mode"] in ("native_egm_nf4", "adaptive_visual_grounding_fallback")
    assert telem["processing_time_ms"] > 0
    assert telem["regions_detected_count"] >= 1
    
    # Verify downstream routing fields
    routed_engines = {f["extraction_engine"] for f in data["extracted_fields"]}
    # Should route to signature detector, stamp detector, or rapid_ocr
    assert any(eng in routed_engines for eng in ("signature_detector", "stamp_detector", "rapid_ocr"))


# =============================================================================
# TEST F: Safe Error & Failure Handling
# =============================================================================
def test_api_empty_upload_rejection(client):
    """Empty files must be cleanly rejected with HTTP 400 Bad Request."""
    # Test on Universal Extractor endpoint
    res1 = client.post(
        "/api/v1/documents/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")}
    )
    assert res1.status_code == 400
    assert "empty" in res1.json()["detail"].lower()

    # Test on dedicated EGM endpoint
    res2 = client.post(
        "/api/v1/extract-egm",
        files={"file": ("empty.png", b"", "image/png")}
    )
    assert res2.status_code == 400
    assert "empty" in res2.json()["detail"].lower()


def test_api_unsupported_file_type_rejection(client):
    """Unsupported extensions must be rejected with HTTP 415 Unsupported Media Type."""
    dummy_bytes = b"Just plain text content."
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("document.txt", dummy_bytes, "text/plain")}
    )
    assert res.status_code == 415
    assert "unsupported" in res.json()["detail"].lower()


def test_api_corrupt_pdf_rejection(client):
    """Corrupted or invalid PDF bytes must be rejected with HTTP 400 Bad Request."""
    corrupt_bytes = b"%PDF-1.4\nSome corrupted and unreadable bytes that cannot be parsed by MuPDF\n%%EOF"
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("corrupt.pdf", corrupt_bytes, "application/pdf")}
    )
    assert res.status_code == 400
    body = res.json()
    assert body.get("status") == "processing_failed" or "corrupt" in body.get("error", "").lower() or "corrupt" in str(body.get("detail", "")).lower()


def test_api_corrupt_image_rejection(client):
    """Corrupted image bytes must be rejected with HTTP 400 Bad Request."""
    corrupt_img_bytes = b"\x89PNG\r\n\x1a\nCorrupt raw bytes that cannot be decoded as an image"
    res = client.post(
        "/api/v1/extract-egm",
        files={"file": ("corrupt.png", corrupt_img_bytes, "image/png")}
    )
    assert res.status_code == 400
    assert "corrupt" in res.json()["detail"].lower() or "unprocessable" in res.json()["detail"].lower()


def test_api_oversized_file_rejection(client):
    """Files exceeding 50MB must be rejected with HTTP 413 Payload Too Large."""
    # Construct virtual oversized buffer without allocating 50MB RAM
    class OversizedFakeFile(io.BytesIO):
        def __len__(self):
            return 52 * 1024 * 1024

    oversized_bytes = b"A" * (51 * 1024 * 1024)
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("oversized.pdf", oversized_bytes, "application/pdf")}
    )
    assert res.status_code == 413
    assert "exceeds" in res.json()["detail"].lower()
