"""
DocuForge AI - Production Hardening, Upload Guard, Prebook & SPA Serving Tests
"""

import fitz
import numpy as np
import pytest
from starlette.testclient import TestClient

import app.main as app_main
from app.api import prebook
from app.config import settings
from app.core.ocr_engine import RapidOCREngine, TesseractOCREngine, get_ocr_engine
from app.core.preprocessing import ImagePreprocessor
from app.core.upload_guard import sanitize_upload_filename
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _make_pdf_bytes(
    pages: int = 1,
    text: str = (
        "TAX INVOICE #INV-2026-001\n"
        "Supplier GSTIN: 27AABCB1518L1ZS\n"
        "Subtotal: Rs. 1,000.00 | IGST 18%: Rs. 180.00 | Grand Total: Rs. 1,180.00"
    ),
) -> bytes:
    doc = fitz.open()
    for idx in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text}\nPage {idx + 1}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_security_headers_and_strict_cors(client):
    res = client.get("/health", headers={"Origin": "https://evil-attacker.example"})
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "content-security-policy" in res.headers
    assert "x-process-time-ms" in res.headers
    assert res.headers.get("access-control-allow-origin") != "https://evil-attacker.example"
    assert res.headers.get("access-control-allow-origin") != "*"


def test_filename_sanitization():
    assert sanitize_upload_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_upload_filename(r"C:\secret\..\invoice final!.pdf") == "invoice_final_.pdf"


@pytest.mark.parametrize("endpoint", ["/v1/ocr", "/v1/extract", "/v1/classify", "/v1/export", "/v1/preview"])
def test_upload_rejects_empty_bad_ext_and_spoofed_magic(client, endpoint):
    empty_res = client.post(endpoint, files={"file": ("empty.pdf", b"", "application/pdf")})
    assert empty_res.status_code == 400

    bad_ext = client.post(endpoint, files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")})
    assert bad_ext.status_code == 415

    spoofed = client.post(endpoint, files={"file": ("fake.pdf", b"NOT_A_REAL_PDF_BODY", "application/pdf")})
    assert spoofed.status_code == 400

    corrupt_pdf = client.post(endpoint, files={"file": ("corrupt.pdf", b"%PDF-1.4\ncorrupt_payload", "application/pdf")})
    assert corrupt_pdf.status_code == 400


def test_pdf_page_bomb_and_image_pixel_bomb_rejected(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", 3)
    bomb_pdf = _make_pdf_bytes(pages=4)
    res = client.post("/v1/classify", files={"file": ("bomb.pdf", bomb_pdf, "application/pdf")})
    assert res.status_code == 413

    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((20, 80), "PIXEL BOMB CHECK", fontsize=14)
    png_bytes = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()

    monkeypatch.setattr(settings, "MAX_IMAGE_PIXELS", 100)
    res_img = client.post("/v1/ocr", files={"file": ("tiny_over_budget.png", png_bytes, "image/png")})
    assert res_img.status_code == 413


def test_valid_pdf_classify_export_and_preview_bounds(client):
    pdf_bytes = _make_pdf_bytes(pages=1)

    classify_res = client.post("/v1/classify", files={"file": ("../../traversal.pdf", pdf_bytes, "application/pdf")})
    assert classify_res.status_code == 200
    assert classify_res.json()["page_count"] == 1

    preview_ok = client.post("/v1/preview?page=1", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
    assert preview_ok.status_code == 200
    assert preview_ok.headers["content-type"] == "image/jpeg"

    preview_oob = client.post("/v1/preview?page=9", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
    assert preview_oob.status_code == 400

    export_res = client.post("/v1/export?format=json", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")})
    assert export_res.status_code == 200
    export_json = export_res.json()
    assert export_json["filename"] == "sample.pdf"
    assert export_json["success"] is True
    assert export_json["page_count"] == 1
    assert "key_values" in export_json


def test_raster_png_ocr_and_preview_page_guard(client):
    doc = fitz.open()
    page = doc.new_page(width=600, height=200)
    page.insert_text((40, 90), "TAX INVOICE INV-9001 TOTAL Rs 1180.00", fontsize=18)
    png_bytes = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()

    res = client.post("/v1/ocr", files={"file": ("receipt.png", png_bytes, "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["page_count"] == 1
    assert "INV" in body["universal_markdown"].upper() or len(body["pages"][0]["lines"]) > 0

    bad_page_preview = client.post("/v1/preview?page=2", files={"file": ("receipt.png", png_bytes, "image/png")})
    assert bad_page_preview.status_code == 400


def test_scanned_pdf_ocr_coordinates_match_page_dimensions(client):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    pix_page = fitz.open()
    p2 = pix_page.new_page(width=600, height=300)
    p2.insert_text((50, 120), "GSTIN 27AABCB1518L1ZS TOTAL 1180.00", fontsize=18)
    img_bytes = p2.get_pixmap(dpi=150).tobytes("png")
    pix_page.close()
    page.insert_image(fitz.Rect(40, 40, 550, 290), stream=img_bytes)
    scanned_pdf = doc.tobytes()
    doc.close()

    res = client.post("/v1/ocr", files={"file": ("scanned_invoice.pdf", scanned_pdf, "application/pdf")})
    assert res.status_code == 200
    body = res.json()
    p = body["pages"][0]
    assert p["width"] > 1000 and p["height"] > 1000
    for ent in body["entities"]:
        assert 0 <= ent["bbox"]["x2"] <= p["width"]
        assert 0 <= ent["bbox"]["y2"] <= p["height"]


def test_ocr_engine_factory_honors_config(monkeypatch):
    monkeypatch.setattr(settings, "OCR_ENGINE_TYPE", "rapidocr")
    assert isinstance(get_ocr_engine(), RapidOCREngine)

    monkeypatch.setattr(settings, "OCR_ENGINE_TYPE", "tesseract")
    assert isinstance(get_ocr_engine(), TesseractOCREngine)


def test_prebook_validation_and_isolated_persistence(client, tmp_path, monkeypatch):
    test_store = tmp_path / "prebookings.jsonl"
    monkeypatch.setattr(prebook, "PREBOOKINGS_FILE", test_store)

    stats_before = client.get("/v1/prebook/stats")
    assert stats_before.status_code == 200
    assert stats_before.json()["total_prebookings"] == 0

    blank_volume = client.post(
        "/v1/prebook",
        json={
            "organization_name": "Acme Corp",
            "contact_name": "Raven",
            "contact_email": "ops@acme.in",
            "business_vertical": "Finance & AP",
            "monthly_document_volume": "   ",
            "primary_use_case": "GST invoice automation",
        },
    )
    assert blank_volume.status_code == 422

    bad_email = client.post(
        "/v1/prebook",
        json={
            "organization_name": "Acme Corp",
            "contact_name": "Raven",
            "contact_email": "not-an-email",
            "business_vertical": "Finance & AP",
            "monthly_document_volume": "50000",
            "primary_use_case": "GST invoice automation",
        },
    )
    assert bad_email.status_code == 422

    ok_res = client.post(
        "/v1/prebook",
        json={
            "organization_name": "Acme Logistics Pvt Ltd",
            "contact_name": "Raven",
            "contact_email": "ops@acmelogistics.in",
            "phone": "+91 9876543210",
            "business_vertical": "Logistics & Supply Chain",
            "monthly_document_volume": "25,000 - 100,000",
            "primary_use_case": "Invoices, bills of lading, and Tally export",
        },
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["status"] == "PREBOOK_CONFIRMED"
    assert body["booking_id"].startswith("DF-PILOT-")
    assert body["queue_position"] == 1

    stats_after = client.get("/v1/prebook/stats")
    assert stats_after.status_code == 200
    assert stats_after.json()["total_prebookings"] == 1
    assert "Logistics & Supply Chain" in stats_after.json()["recent_verticals"]


def test_deskew_handles_both_hough_shapes(monkeypatch):
    prep = ImagePreprocessor()
    blank = np.zeros((200, 300), dtype=np.uint8)

    # Simulate both OpenCV shapes: (N, 4) and (N, 1, 4)
    monkeypatch.setattr("cv2.HoughLinesP", lambda *a, **k: np.array([[10, 20, 200, 20]], dtype=np.int32))
    out_2d, angle_2d = prep._deskew(blank)
    assert out_2d.shape == blank.shape and angle_2d == 0.0

    monkeypatch.setattr("cv2.HoughLinesP", lambda *a, **k: np.array([[[10, 20, 200, 25]]], dtype=np.int32))
    out_3d, _ = prep._deskew(blank)
    assert out_3d.shape == blank.shape


def test_spa_dist_and_api_404_routing(client, tmp_path, monkeypatch):
    fake_dist = tmp_path / "dist"
    fake_dist.mkdir()
    (fake_dist / "index.html").write_text("<!doctype html><title>DocuForge AI</title>", encoding="utf-8")
    monkeypatch.setattr(app_main, "_DIST_DIR", fake_dist)

    assert client.get("/v1/nonexistent-endpoint").status_code == 404
    assert client.post("/v1/nonexistent-endpoint").status_code == 404
    assert client.post("/unknown-spa-post").status_code == 404
    assert client.get("/health/extra").status_code == 404
    assert client.get("/missing-asset.js").status_code == 404

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "DocuForge" in root_res.text or "<!doctype html>" in root_res.text.lower()
    assert client.get("/workbench").status_code == 200

    empty_dist = tmp_path / "missing_dist"
    monkeypatch.setattr(app_main, "_DIST_DIR", empty_dist)
    assert client.get("/").status_code == 404
