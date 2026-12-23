"""
DocuForge AI — Step 8 Security & Production Hardening Test Suite
================================================================
Comprehensive automated security testing across 20 distinct threat vectors:
 1. Unsupported file extensions
 2. MIME-type spoofing
 3. Invalid binary file signatures (magic bytes)
 4. Empty uploads (0-byte payloads)
 5. Corrupted PDF documents
 6. Corrupted raster images
 7. Oversized file uploads
 8. Excessive PDF page counts (page flood)
 9. Oversized image dimensions (decompression bomb defense)
10. Path traversal filename neutralization
11. Unauthorized API requests (missing credentials)
12. Invalid API key authentication
13. Valid API key authentication
14. CORS restrictions and credential policy
15. Temporary file cleanup after successful processing
16. Temporary file cleanup after processing exception
17. Sensitive PII data masking in routine logs
18. Traceback and internal path leakage in error responses
19. Malformed request payloads
20. Concurrent access and GPU VRAM semaphore control
"""

import io
import os
import logging
import asyncio
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import cv2
import numpy as np
from PIL import Image
import fitz  # PyMuPDF
from starlette.testclient import TestClient

from app.main import app
from app.config import settings
from app.core.security import (
    validate_upload_file,
    secure_temp_file,
    sanitize_filename,
    verify_api_key,
    get_gpu_semaphore,
    PIIMaskingFilter,
    safe_error_message,
    validate_security_configuration,
    SUPPORTED_EXTENSIONS
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _generate_valid_png_bytes(w: int = 100, h: int = 100) -> bytes:
    """Generates in-memory valid PNG with proper magic bytes."""
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_valid_jpeg_bytes(w: int = 100, h: int = 100) -> bytes:
    """Generates in-memory valid JPEG with proper magic bytes."""
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _generate_valid_pdf_bytes(pages: int = 1) -> bytes:
    """Generates in-memory valid PDF with proper magic bytes."""
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=300, height=300)
        page.insert_text((50, 50), f"Synthetic Test Document Page {i+1}")
    buf = doc.tobytes()
    doc.close()
    return buf


# =============================================================================
# Vector 1: Unsupported File Extensions
# =============================================================================
def test_unsupported_file_extension(client):
    """Verifies executable, script, and unsupported file extensions are rejected with 415 or 400."""
    invalid_files = [
        ("malware.exe", b"MZ\x90\x00\x03\x00\x00\x00"),
        ("exploit.sh", b"#!/bin/bash\nrm -rf /"),
        ("script.bat", b"@echo off\ndir"),
        ("payload.py", b"import os\nos.system('calc')"),
    ]
    for filename, content in invalid_files:
        res = client.post(
            "/api/v1/documents/extract",
            files={"file": (filename, content, "application/octet-stream")}
        )
        assert res.status_code in (400, 415), f"Expected 400/415 for {filename}, got {res.status_code}"
        assert "unsupported" in res.text.lower() or "format" in res.text.lower()


# =============================================================================
# Vector 2: MIME-Type Spoofing
# =============================================================================
def test_mime_type_spoofing(client):
    """Verifies that an HTML or script payload with spoofed MIME/extension is rejected."""
    html_content = b"<html><head><script>alert('xss')</script></head><body>evil</body></html>"
    # Claimed to be .pdf with text/html MIME
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("fake_doc.pdf", html_content, "text/html")}
    )
    assert res.status_code == 400
    assert "signature mismatch" in res.text.lower() or "conflicts" in res.text.lower()


# =============================================================================
# Vector 3: Invalid Binary File Signatures (Magic Bytes)
# =============================================================================
def test_invalid_file_signature_magic_bytes(client):
    """Verifies that plain text or random binary masquerading as PDF or PNG is rejected."""
    bogus_pdf = b"This is plain text with no PDF magic bytes."
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("spoofed.pdf", bogus_pdf, "application/pdf")}
    )
    assert res.status_code == 400
    assert "signature mismatch" in res.text.lower()


# =============================================================================
# Vector 4: Empty Uploads (0-Byte Payloads)
# =============================================================================
def test_empty_upload_rejection(client):
    """Verifies that 0-byte uploads are rejected with HTTP 400 Bad Request."""
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")}
    )
    assert res.status_code == 400
    assert "empty" in res.text.lower()


# =============================================================================
# Vector 5: Corrupted PDF Documents
# =============================================================================
def test_corrupted_pdf_rejection(client):
    """Verifies that truncated or internally corrupted PDFs are safely rejected."""
    corrupt_pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n" + b"\xFF" * 128
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("corrupt.pdf", corrupt_pdf, "application/pdf")}
    )
    assert res.status_code == 400
    assert any(term in res.text.lower() for term in ("corrupt", "malformed", "zero readable pages"))


# =============================================================================
# Vector 6: Corrupted Raster Images
# =============================================================================
def test_corrupted_image_rejection(client):
    """Verifies that invalid or truncated image binaries are safely rejected."""
    corrupt_jpeg = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\x00" * 32
    res = client.post(
        "/api/v1/documents/extract",
        files={"file": ("corrupt.jpg", corrupt_jpeg, "image/jpeg")}
    )
    assert res.status_code == 400
    assert "corrupt" in res.text.lower() or "unprocessable" in res.text.lower()


# =============================================================================
# Vector 7: Oversized File Uploads
# =============================================================================
def test_oversized_upload_rejection():
    """Verifies that uploads exceeding the configured maximum size are rejected with 413."""
    with patch.object(settings, "MAX_UPLOAD_SIZE_MB", 1):
        oversized_data = b"%PDF-1.4\n" + b"A" * (2 * 1024 * 1024)  # 2MB > 1MB limit
        with pytest.raises(Exception) as exc_info:
            validate_upload_file(oversized_data, "large.pdf", "application/pdf")
        assert exc_info.value.status_code == 413


# =============================================================================
# Vector 8: Excessive PDF Page Counts (Page Flood)
# =============================================================================
def test_excessive_pdf_page_count_rejection():
    """Verifies that PDFs exceeding MAX_PDF_PAGES are rejected with HTTP 400."""
    with patch.object(settings, "MAX_PDF_PAGES", 5):
        excessive_pdf = _generate_valid_pdf_bytes(pages=8)
        with pytest.raises(Exception) as exc_info:
            validate_upload_file(excessive_pdf, "long.pdf", "application/pdf")
        assert exc_info.value.status_code == 400
        assert "page count" in exc_info.value.detail.lower()


# =============================================================================
# Vector 9: Oversized Image Dimensions (Decompression Bomb Defense)
# =============================================================================
def test_oversized_image_dimensions_rejection():
    """Verifies that images exceeding dimension or total pixel limits are rejected."""
    with patch.object(settings, "MAX_IMAGE_DIMENSION_PX", 500):
        large_dim_png = _generate_valid_png_bytes(w=600, h=400)
        with pytest.raises(Exception) as exc_info:
            validate_upload_file(large_dim_png, "huge.png", "image/png")
        assert exc_info.value.status_code == 400
        assert "dimension" in exc_info.value.detail.lower()


# =============================================================================
# Vector 10: Path Traversal Filename Neutralization
# =============================================================================
def test_path_traversal_filename_neutralization():
    """Verifies that client filenames with directory traversal sequences cannot escape temporary storage."""
    traversal_names = [
        "../../etc/passwd.pdf",
        "..\\..\\Windows\\System32\\calc.exe.png",
        "....//....//injected.pdf",
        "/absolute/root/path.jpg",
    ]
    sample_png = _generate_valid_png_bytes(50, 50)
    for bad_name in traversal_names:
        clean_name = sanitize_filename(bad_name)
        assert "/" not in clean_name
        assert "\\" not in clean_name
        assert ".." not in clean_name

        with secure_temp_file(sample_png, bad_name) as (temp_path, safe_name):
            assert temp_path.exists()
            assert not str(temp_path).startswith(bad_name)
            assert temp_path.name.startswith("doc_")
            assert "/" not in safe_name and "\\" not in safe_name


# =============================================================================
# Vector 11: Unauthorized API Requests (Missing Credentials)
# =============================================================================
def test_unauthorized_api_requests(client):
    """Verifies that requests without credentials are rejected with 401 when auth is enabled."""
    with patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", "test-secret-key-32-chars-long-1234"):
        res = client.post(
            "/v1/validate",
            json={"gstin": "27AABCB1518L1ZS"}
        )
        assert res.status_code == 401
        assert "WWW-Authenticate" in res.headers
        assert "missing" in res.text.lower() or "unauthorized" in res.text.lower()


# =============================================================================
# Vector 12: Invalid API Keys
# =============================================================================
def test_invalid_api_keys(client):
    """Verifies that forged or incorrect API keys are rejected with 401."""
    with patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", "test-secret-key-32-chars-long-1234"):
        # Test wrong X-API-Key
        res1 = client.post(
            "/v1/validate",
            headers={"X-API-Key": "wrong-api-key"},
            json={"gstin": "27AABCB1518L1ZS"}
        )
        assert res1.status_code == 401
        assert "invalid" in res1.text.lower()

        # Test wrong Bearer token
        res2 = client.post(
            "/v1/validate",
            headers={"Authorization": "Bearer wrong-token"},
            json={"gstin": "27AABCB1518L1ZS"}
        )
        assert res2.status_code == 401
        assert "invalid" in res2.text.lower()


# =============================================================================
# Vector 13: Valid API Key Requests
# =============================================================================
def test_valid_api_key_requests(client):
    """Verifies that requests with the valid API key are accepted."""
    valid_key = "test-secret-key-32-chars-long-1234"
    with patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", valid_key):
        res = client.post(
            "/v1/validate",
            headers={"X-API-Key": valid_key},
            json={
                "gstin": "27AABCB1518L1ZS",
                "pan": "AABCB1518L",
                "subtotal": 100.0,
                "tax_amount": 18.0,
                "total_amount": 118.0
            }
        )
        assert res.status_code == 200
        data = res.json()
        assert data["is_valid"] is True


# =============================================================================
# Vector 14: CORS Restrictions and Credential Policy
# =============================================================================
def test_cors_restrictions_and_credential_policy(client):
    """Verifies that CORS origins do not combine wildcard '*' with credentials."""
    from app.main import cors_origins
    assert "*" not in cors_origins, "Wildcard '*' origin must never be permitted with credentials"

    # Test an OPTIONS preflight request from an allowed origin
    res = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET"
        }
    )
    assert res.status_code == 200
    assert "access-control-allow-origin" in res.headers


# =============================================================================
# Vector 15: Temporary File Cleanup After Successful Processing
# =============================================================================
def test_temporary_file_cleanup_after_success():
    """Verifies that secure_temp_file removes files and temporary directories upon normal completion."""
    sample_pdf = _generate_valid_pdf_bytes(1)
    file_path = None
    dir_path = None

    with secure_temp_file(sample_pdf, "test_doc.pdf") as (temp_path, safe_name):
        file_path = temp_path
        dir_path = temp_path.parent
        assert file_path.exists(), "File must exist within the context"
        assert dir_path.exists(), "Temp dir must exist within the context"

    assert not file_path.exists(), "Temporary file must be deleted upon exit"
    assert not dir_path.exists(), "Temporary directory must be deleted upon exit"


# =============================================================================
# Vector 16: Temporary File Cleanup After Processing Exception
# =============================================================================
def test_temporary_file_cleanup_after_failure():
    """Verifies that secure_temp_file cleans up files even when an unhandled exception occurs."""
    sample_png = _generate_valid_png_bytes(50, 50)
    file_path = None
    dir_path = None

    try:
        with secure_temp_file(sample_png, "fail_doc.png") as (temp_path, safe_name):
            file_path = temp_path
            dir_path = temp_path.parent
            assert file_path.exists()
            raise RuntimeError("Simulated mid-pipeline pipeline crash!")
    except RuntimeError:
        pass

    assert not file_path.exists(), "Temporary file must be deleted after exception"
    assert not dir_path.exists(), "Temporary directory must be deleted after exception"


# =============================================================================
# Vector 17: Sensitive PII Data Masking in Routine Logs
# =============================================================================
def test_sensitive_data_leakage_in_logs():
    """Verifies that PIIMaskingFilter redacts Aadhaar, PAN, and phone numbers in log records."""
    pii_filter = PIIMaskingFilter()

    # Create dummy LogRecord
    record = logging.LogRecord(
        name="DocuForge.Test",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="Processing customer with Aadhaar 4305 6179 2352, PAN ABCDE1234F, and Phone 9676000948",
        args=(),
        exc_info=None
    )

    pii_filter.filter(record)
    assert "4305 6179 2352" not in record.msg, "Aadhaar number must be masked"
    assert "XXXX-XXXX-2352" in record.msg, "Aadhaar must be replaced with masked format"

    assert "ABCDE1234F" not in record.msg, "PAN must be masked"
    assert "XXXXX1234F" in record.msg, "PAN must be replaced with masked format"

    assert "9676000948" not in record.msg, "Phone number must be masked"
    assert "XXXXXX0948" in record.msg, "Phone number must be replaced with masked format"


# =============================================================================
# Vector 18: Traceback and Internal Path Leakage in Error Responses
# =============================================================================
def test_traceback_leakage_in_api_responses(client):
    """Verifies that unhandled internal server errors do not expose Python tracebacks or host paths."""
    # Force an internal error in /v1/validate by mocking
    with patch("app.core.nlp_engine.DocumentNLPEngine.validate_gstin_checksum", side_effect=Exception("Database connection timeout at /app/docuforge/secret_db.py")):
        res = client.post(
            "/v1/validate",
            json={"gstin": "27AABCB1518L1ZS"}
        )
        assert res.status_code == 500
        data = res.json()
        assert "/app/docuforge" not in data.get("message", "")
        assert "Traceback" not in data.get("message", "")


# =============================================================================
# Vector 19: Malformed Request Payloads
# =============================================================================
def test_malformed_request_body(client):
    """Verifies that non-JSON or schema-violating bodies return HTTP 422 Unprocessable Entity."""
    res = client.post(
        "/v1/validate",
        content=b"not valid json at all {{{",
        headers={"Content-Type": "application/json"}
    )
    assert res.status_code == 422


# =============================================================================
# Vector 20: Concurrent Access and GPU VRAM Semaphore Control
# =============================================================================
def test_concurrent_upload_and_gpu_semaphore():
    """Verifies that the GPU semaphore exists, has valid capacity, and serializes locks."""
    sem = get_gpu_semaphore()
    assert isinstance(sem, asyncio.Semaphore)
    assert sem._value == settings.MAX_CONCURRENT_EXTRACTIONS

    async def _simulate_task():
        async with sem:
            await asyncio.sleep(0.01)

    # Run simulated concurrent tasks through semaphore
    async def _run_group():
        await asyncio.gather(_simulate_task(), _simulate_task(), _simulate_task())

    asyncio.run(_run_group())
    assert sem._value == settings.MAX_CONCURRENT_EXTRACTIONS


# =============================================================================
# Vector 21: Production Startup Rejection when Authentication is Disabled
# =============================================================================
def test_production_startup_rejection_auth_disabled():
    """Verifies that application startup raises RuntimeError if ENVIRONMENT=production but auth is disabled."""
    with patch.object(settings, "ENVIRONMENT", "production"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", False):
        with pytest.raises(RuntimeError) as exc_info:
            validate_security_configuration(settings)
        assert "DOCUFORGE_AUTH_ENABLED" in str(exc_info.value)
        assert "production" in str(exc_info.value).lower()

        # Also verify through FastAPI TestClient lifespan execution
        with pytest.raises(RuntimeError) as exc_lifespan:
            with TestClient(app) as _:
                pass
        assert "DOCUFORGE_AUTH_ENABLED" in str(exc_lifespan.value)


# =============================================================================
# Vector 22: Production Startup Rejection for Missing or Insecure API Secret
# =============================================================================
def test_production_startup_rejection_missing_or_invalid_secret():
    """Verifies that application startup raises RuntimeError if API secret is missing or insecure."""
    # Test empty API key
    with patch.object(settings, "ENVIRONMENT", "production"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", ""):
        with pytest.raises(RuntimeError) as exc_info:
            validate_security_configuration(settings)
        assert "DOCUFORGE_API_KEY" in str(exc_info.value)

        # Also verify through FastAPI TestClient lifespan execution
        with pytest.raises(RuntimeError) as exc_lifespan:
            with TestClient(app) as _:
                pass
        assert "DOCUFORGE_API_KEY" in str(exc_lifespan.value)

    # Test short API key (< 16 chars)
    with patch.object(settings, "ENVIRONMENT", "production"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", "short-secret"):
        with pytest.raises(RuntimeError) as exc_info:
            validate_security_configuration(settings)
        assert "at least 16 characters" in str(exc_info.value)

    # Test default placeholder
    with patch.object(settings, "ENVIRONMENT", "production"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", "your-secret-api-key-here-min-32-chars"):
        with pytest.raises(RuntimeError) as exc_info:
            validate_security_configuration(settings)
        assert "insecure default placeholder" in str(exc_info.value)


# =============================================================================
# Vector 23: Production Startup Acceptance for Valid Production Configuration
# =============================================================================
def test_production_startup_acceptance_valid_configuration():
    """Verifies that valid production configuration passes startup validation without error."""
    valid_prod_key = "prod-secret-key-high-entropy-64-characters-long-valid-for-prod"
    with patch.object(settings, "ENVIRONMENT", "production"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", True), \
         patch.object(settings, "DOCUFORGE_API_KEY", valid_prod_key):
        # Should execute cleanly without raising any exception
        validate_security_configuration(settings)


# =============================================================================
# Vector 24: OpenAPI / Swagger Exposure Disabled when ENABLE_DOCS=False
# =============================================================================
def test_openapi_disabled_when_enable_docs_false():
    """Verifies that /openapi.json, /docs, and /redoc return 404 when ENABLE_DOCS=False."""
    import importlib
    import app.main
    with patch.object(settings, "ENABLE_DOCS", False):
        importlib.reload(app.main)
        try:
            with TestClient(app.main.app) as c:
                assert c.get("/openapi.json").status_code == 404
                assert c.get("/docs").status_code == 404
                assert c.get("/redoc").status_code == 404
        finally:
            importlib.reload(app.main)


# =============================================================================
# Vector 25: OpenAPI / Swagger Exposure Enabled in Development when ENABLE_DOCS=True
# =============================================================================
def test_openapi_enabled_when_enable_docs_true():
    """Verifies that /openapi.json, /docs, and /redoc return 200 when ENABLE_DOCS=True."""
    import importlib
    import app.main
    with patch.object(settings, "ENABLE_DOCS", True):
        importlib.reload(app.main)
        try:
            with TestClient(app.main.app) as c:
                assert c.get("/openapi.json").status_code == 200
                assert c.get("/docs").status_code == 200
                assert c.get("/redoc").status_code == 200
        finally:
            importlib.reload(app.main)


# =============================================================================
# Vector 26: Development Mode Permissive Default Preservation
# =============================================================================
def test_development_defaults_preservation():
    """Verifies that local development allows unauthenticated startup without error."""
    with patch.object(settings, "ENVIRONMENT", "development"), \
         patch.object(settings, "DOCUFORGE_AUTH_ENABLED", False):
        validate_security_configuration(settings)

