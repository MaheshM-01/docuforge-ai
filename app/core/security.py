"""
DocuForge AI — Security, Privacy & Upload Hardening Engine
==========================================================
Provides comprehensive application security mechanisms:
1. Binary magic bytes and file signature verification.
2. Resource bounds enforcement (file size, PDF pages, image decompression bombs).
3. Server-side UUID filename generation and path-traversal neutralization.
4. Constant-time API Key authentication dependency.
5. Asynchronous GPU VRAM concurrency control.
6. PII-safe logging filter (Aadhaar, PAN, phone number masking).
7. Standardized, safe error message formatting.
"""

import os
import re
import io
import uuid
import shutil
import logging
import secrets
import tempfile
import asyncio
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, Tuple, Set, Dict, Any, Generator

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import fitz  # PyMuPDF
from fastapi import Request, HTTPException, status, Header

from app.config import settings

logger = logging.getLogger("DocuForge.Security")

# -----------------------------------------------------------------------------
# 1. Allowed Formats & Magic Byte Signatures
# -----------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: Set[str] = {
    ".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"
}

# Magic byte signatures for supported file types
MAGIC_SIGNATURES: Dict[str, List[bytes] if "List" in globals() else Any] = {
    ".pdf": [b"%PDF-"],
    ".jpg": [b"\xFF\xD8\xFF"],
    ".jpeg": [b"\xFF\xD8\xFF"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".bmp": [b"BM"],
    ".tiff": [b"II*\x00", b"MM\x00*"],
    ".tif": [b"II*\x00", b"MM\x00*"],
}

MIME_TYPE_MAPPING: Dict[str, Set[str]] = {
    ".pdf": {"application/pdf", "application/x-pdf"},
    ".jpg": {"image/jpeg", "image/jpg", "image/pjpeg"},
    ".jpeg": {"image/jpeg", "image/jpg", "image/pjpeg"},
    ".png": {"image/png", "image/x-png"},
    ".bmp": {"image/bmp", "image/x-bmp", "image/x-ms-bmp"},
    ".tiff": {"image/tiff", "image/x-tiff"},
    ".tif": {"image/tiff", "image/x-tiff"},
}

# Configure Pillow decompression bomb ceiling
Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS


def sanitize_filename(filename: Optional[str]) -> str:
    """
    Extracts pure base filename, strips path traversal sequences ('../', '..\\'),
    and neutralizes control characters.
    """
    if not filename:
        return f"unnamed_document_{uuid.uuid4().hex[:8]}"
    # Strip directory components across both Windows and POSIX separators
    clean_name = Path(filename).name
    # Remove null bytes, path separators, and leading dots
    clean_name = re.sub(r"[\x00/\\:]+", "_", clean_name).strip(". ")
    return clean_name or f"document_{uuid.uuid4().hex[:8]}"


def validate_magic_bytes(file_bytes: bytes, ext: str) -> bool:
    """Verifies that the binary header matches the claimed file extension."""
    signatures = MAGIC_SIGNATURES.get(ext)
    if not signatures:
        return False
    return any(file_bytes.startswith(sig) for sig in signatures)


def validate_upload_file(
    file_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str] = None
) -> str:
    """
    Comprehensive multi-layer upload validation:
    1. Rejects missing or empty payloads.
    2. Enforces maximum file size limit.
    3. Enforces supported file extensions.
    4. Validates genuine binary magic bytes against extension.
    5. Checks MIME type consistency if provided.
    6. Validates structural document integrity (non-corrupt PDF / image).
    7. Enforces PDF page-count limits.
    8. Enforces image dimension and pixel-count limits (decompression bomb defense).

    Returns sanitized file extension on success; raises HTTPException on failure.
    """
    # 1. Non-empty check
    if not file_bytes or len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes received)."
        )

    # 2. Maximum file size check
    max_bytes = settings.MAX_UPLOAD_SIZE_BYTES
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum permitted limit of {settings.MAX_UPLOAD_SIZE_MB}MB."
        )

    # 3. Filename and Extension check
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload request."
        )

    clean_filename = sanitize_filename(filename)
    ext = Path(clean_filename).suffix.lower()

    if not ext or ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file format '{ext}'. Allowed formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    # 4. Binary Magic Bytes Validation
    if not validate_magic_bytes(file_bytes, ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File signature mismatch: binary header does not match expected signature for '{ext}'."
        )

    # 5. MIME Type consistency check (if provided and not generic octet-stream)
    if content_type and content_type.lower() != "application/octet-stream":
        expected_mimes = MIME_TYPE_MAPPING.get(ext, set())
        if expected_mimes and content_type.lower() not in expected_mimes:
            logger.warning(
                f"MIME type mismatch for {clean_filename}: header={content_type}, expected={expected_mimes}"
            )
            # When header clearly contradicts (e.g. text/html uploaded as .pdf), reject
            if "text/html" in content_type.lower() or "text/plain" in content_type.lower():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"MIME type '{content_type}' conflicts with claimed file extension '{ext}'."
                )

    # 6. Deep Structural Document Validation
    if ext == ".pdf":
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = len(doc)
            if page_count == 0:
                doc.close()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="PDF document contains zero readable pages."
                )
            if page_count > settings.MAX_PDF_PAGES:
                doc.close()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"PDF page count ({page_count}) exceeds maximum permitted limit ({settings.MAX_PDF_PAGES} pages)."
                )
            doc.close()
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Corrupted or malformed PDF document: {safe_error_message(e)}"
            )
    else:
        # Image deep validation & decompression bomb protection
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                # Verify structural image integrity
                img.verify()
                w, h = img.size
                total_pixels = w * h

                if total_pixels > settings.MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image pixel count ({total_pixels:,}) exceeds maximum permitted limit ({settings.MAX_IMAGE_PIXELS:,} px)."
                    )
                if w > settings.MAX_IMAGE_DIMENSION_PX or h > settings.MAX_IMAGE_DIMENSION_PX:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image dimensions ({w}x{h}) exceed maximum permitted dimension ({settings.MAX_IMAGE_DIMENSION_PX}px)."
                    )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unprocessable or corrupted image document: {safe_error_message(e)}"
            )

    return ext


# -----------------------------------------------------------------------------
# 2. Secure Temporary File Management
# -----------------------------------------------------------------------------

@contextmanager
def secure_temp_file(
    file_bytes: bytes,
    original_filename: Optional[str] = None,
    prefix: str = "docuforge_"
) -> Generator[Tuple[Path, str], None, None]:
    """
    Context manager that generates a safe, isolated temporary file:
    - Never uses raw client filename on the filesystem.
    - Generates a server-side random UUID filename.
    - Eliminates path traversal vulnerabilities.
    - Guarantees complete cleanup of temporary directory upon exit or exception.

    Yields (temp_file_path, sanitized_display_name).
    """
    clean_name = sanitize_filename(original_filename)
    ext = Path(clean_name).suffix.lower() if clean_name else ".bin"
    if ext not in SUPPORTED_EXTENSIONS:
        ext = ".bin"

    temp_dir = tempfile.mkdtemp(prefix=prefix)
    random_filename = f"doc_{uuid.uuid4().hex}{ext}"
    temp_path = Path(temp_dir) / random_filename

    try:
        with open(temp_path, "wb") as f:
            f.write(file_bytes)
        yield temp_path, clean_name
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# -----------------------------------------------------------------------------
# 3. API Key Authentication Dependency
# -----------------------------------------------------------------------------

async def verify_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
) -> bool:
    """
    FastAPI security dependency enforcing API Key authentication:
    - Supports 'X-API-Key' header or 'Authorization: Bearer <key>'.
    - Uses constant-time comparison (secrets.compare_digest) to prevent timing attacks.
    - When settings.DOCUFORGE_AUTH_ENABLED is False, permits access (local dev mode).
    - When settings.DOCUFORGE_AUTH_ENABLED is True, strictly requires a valid key.
    """
    if not settings.DOCUFORGE_AUTH_ENABLED:
        return True

    provided_key: Optional[str] = None

    if x_api_key:
        provided_key = x_api_key.strip()
    elif authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided_key = parts[1]
        elif len(parts) == 1:
            provided_key = parts[0]

    if not provided_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide credentials via 'X-API-Key' or 'Authorization: Bearer <key>' header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected_key = settings.DOCUFORGE_API_KEY
    if not expected_key:
        logger.error("Authentication is enabled but DOCUFORGE_API_KEY is not configured in settings.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server authentication configuration error."
        )

    if not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return True


# -----------------------------------------------------------------------------
# 4. Asynchronous GPU VRAM Concurrency Control
# -----------------------------------------------------------------------------

_gpu_semaphore: Optional[asyncio.Semaphore] = None


def get_gpu_semaphore() -> asyncio.Semaphore:
    """Returns singleton asyncio.Semaphore to protect 8GB GPU VRAM from concurrent exhaustion."""
    global _gpu_semaphore
    if _gpu_semaphore is None:
        _gpu_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_EXTRACTIONS)
    return _gpu_semaphore


# -----------------------------------------------------------------------------
# 5. Privacy & PII-Safe Logging Filter
# -----------------------------------------------------------------------------

class PIIMaskingFilter(logging.Filter):
    """
    Logging filter that intercepts and sanitizes sensitive customer PII:
    - Masks 12-digit Aadhaar numbers: XXXX-XXXX-1234
    - Masks 10-character PAN card numbers: XXXXX1234X
    - Masks 10-digit Indian phone numbers: XXXXXX1234
    """

    AADHAAR_REGEX = re.compile(r"\b(\d{4})[\s-](\d{4})[\s-](\d{4})\b")
    AADHAAR_RAW_REGEX = re.compile(r"\b(\d{8})(\d{4})\b")
    PAN_REGEX = re.compile(r"\b([A-Z]{5})(\d{4}[A-Z])\b")
    PHONE_REGEX = re.compile(r"\b([6-9]\d{5})(\d{4})\b")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            msg = record.msg
            msg = self.AADHAAR_REGEX.sub(r"XXXX-XXXX-\3", msg)
            msg = self.AADHAAR_RAW_REGEX.sub(r"XXXXXXXX\2", msg)
            msg = self.PAN_REGEX.sub(r"XXXXX\2", msg)
            msg = self.PHONE_REGEX.sub(r"XXXXXX\2", msg)
            record.msg = msg
        return True


def install_pii_logger_filter() -> None:
    """Attaches PIIMaskingFilter to all DocuForge loggers."""
    pii_filter = PIIMaskingFilter()
    for name in ["DocuForge", "DocuForge.Server", "DocuForge.Security", "uvicorn", "uvicorn.access"]:
        log = logging.getLogger(name)
        log.addFilter(pii_filter)


# -----------------------------------------------------------------------------
# 6. Safe Error Response Sanitization
# -----------------------------------------------------------------------------

def safe_error_message(exc: Exception) -> str:
    """
    Produces a safe, client-facing error description without exposing internal
    filesystem paths, source code line numbers, or internal model state.
    """
    raw_str = str(exc)
    # Strip Windows or POSIX filesystem paths
    sanitized = re.sub(r"[A-Za-z]:\\[^:\s\n]+", "[internal path]", raw_str)
    sanitized = re.sub(r"/(?:[a-zA-Z0-9_\-\.]+/)+[a-zA-Z0-9_\-\.]+", "[internal path]", sanitized)
    # Truncate overly long error messages
    if len(sanitized) > 150:
        sanitized = sanitized[:147] + "..."
    return sanitized or "Operation failed."


# -----------------------------------------------------------------------------
# 7. Step 8 Production Security Invariant Validation
# -----------------------------------------------------------------------------

INSECURE_API_KEYS = {
    "",
    "your-secret-api-key-here-min-32-chars",
    "changeme",
    "secret",
    "placeholder",
    "admin",
    "password",
    "default",
    "12345678",
}


def validate_security_configuration(cfg: Optional[Any] = None) -> None:
    """
    Enforces Step 8 production security invariants at application startup:
    1. If ENVIRONMENT == 'production', DOCUFORGE_AUTH_ENABLED must be explicitly True.
    2. If authentication is enabled in production (or any environment), DOCUFORGE_API_KEY
       must be present, non-empty, and valid (minimum 16 characters in production,
       and not an insecure default placeholder).
    3. Never exposes actual secrets in logs or error messages.

    Raises RuntimeError on configuration violation to safely abort application startup.
    """
    if cfg is None:
        from app.config import settings as cfg

    env = (getattr(cfg, "ENVIRONMENT", "") or "").strip().lower()
    auth_enabled = bool(getattr(cfg, "DOCUFORGE_AUTH_ENABLED", False))
    api_key = (getattr(cfg, "DOCUFORGE_API_KEY", "") or "").strip()

    if env == "production":
        if not auth_enabled:
            logger.critical("PRODUCTION STARTUP HALTED: DOCUFORGE_AUTH_ENABLED must be explicitly True in production.")
            raise RuntimeError(
                "Production startup configuration error: DOCUFORGE_AUTH_ENABLED must be explicitly True "
                "when ENVIRONMENT is 'production'."
            )

        if not api_key:
            logger.critical("PRODUCTION STARTUP HALTED: DOCUFORGE_API_KEY is missing or empty in production.")
            raise RuntimeError(
                "Production startup configuration error: DOCUFORGE_API_KEY must be configured "
                "when authentication is enabled in production."
            )

        if len(api_key) < 16:
            logger.critical("PRODUCTION STARTUP HALTED: DOCUFORGE_API_KEY is too short (min 16 characters required).")
            raise RuntimeError(
                "Production startup configuration error: DOCUFORGE_API_KEY must be at least 16 characters in production."
            )

        if api_key.lower() in INSECURE_API_KEYS:
            logger.critical("PRODUCTION STARTUP HALTED: DOCUFORGE_API_KEY cannot use an insecure default placeholder.")
            raise RuntimeError(
                "Production startup configuration error: DOCUFORGE_API_KEY cannot be an insecure default placeholder."
            )

        logger.info("🔒 Production security invariants verified: Authentication active with valid secret key.")
    else:
        # Non-production environments (development, staging, test)
        if auth_enabled and not api_key:
            logger.critical("STARTUP HALTED: DOCUFORGE_API_KEY must be configured when DOCUFORGE_AUTH_ENABLED is True.")
            raise RuntimeError(
                "Startup configuration error: DOCUFORGE_API_KEY must be configured when DOCUFORGE_AUTH_ENABLED is True."
            )
        logger.info(f"ℹ️ Security configuration verified for environment '{env}' (auth_enabled={auth_enabled}).")

