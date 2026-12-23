"""
DocuForge AI - Shared Upload Security Guard, Bomb Protection & Threadpool Helpers
Enforces filename sanitization, extension allowlist, byte caps, magic bytes, PDF page limits,
and raster decompression-bomb limits at the API boundary.
"""

import io
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Callable, Tuple, TypeVar

from fastapi import HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
import fitz
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.core.pipeline import DocuForgePipeline

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}

_HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)

_PIPELINE_LOCK = threading.Lock()
_PIPELINE_INSTANCE: DocuForgePipeline | None = None
_T = TypeVar("_T")


def get_pipeline() -> DocuForgePipeline:
    """Thread-safe lazy singleton for DocuForgePipeline."""
    global _PIPELINE_INSTANCE
    if _PIPELINE_INSTANCE is None:
        with _PIPELINE_LOCK:
            if _PIPELINE_INSTANCE is None:
                _PIPELINE_INSTANCE = DocuForgePipeline()
    return _PIPELINE_INSTANCE


def sanitize_upload_filename(raw_name: str | None) -> str:
    """Strip directory traversal components and unsafe characters from an upload filename."""
    if not raw_name or not raw_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file uploaded",
        )
    base_name = Path(raw_name.replace("\\", "/")).name
    clean_name = re.sub(r"[^A-Za-z0-9._-]", "_", base_name).strip("._")
    if not clean_name:
        clean_name = "document"
    ext = Path(base_name).suffix.lower()
    if ext and not clean_name.lower().endswith(ext):
        clean_name = f"{clean_name}{ext}"
    return clean_name[:180]


def verify_magic_bytes(header: bytes, ext: str) -> bool:
    """Verify file header magic bytes match the declared extension."""
    if ext == ".pdf":
        return header.lstrip()[:5] == b"%PDF-"
    if ext in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {".tif", ".tiff"}:
        return header.startswith((b"II*\x00", b"MM\x00*"))
    if ext == ".bmp":
        return header.startswith(b"BM")
    if ext == ".webp":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    return False


def _validate_document_structure(content: bytes, ext: str) -> None:
    """Reject corrupt/encrypted PDFs, PDF page bombs, and raster pixel bombs."""
    if ext == ".pdf":
        try:
            with fitz.open(stream=content, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail="Encrypted or password-protected PDFs are not supported.",
                    )
                page_count = len(doc)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF is corrupted or malformed.",
            ) from exc

        if page_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF contains 0 pages.",
            )
        if page_count > settings.MAX_PDF_PAGES:
            raise HTTPException(
                status_code=_HTTP_413,
                detail=f"PDF page count ({page_count}) exceeds limit of {settings.MAX_PDF_PAGES} pages.",
            )
        return

    # Raster image validation with decompression bomb guard
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(content)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > settings.MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=_HTTP_413,
                    detail="Image dimensions exceed maximum allowed pixel budget.",
                )
            img.verify()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=_HTTP_413,
            detail="Image exceeds decompression bomb pixel limit.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image is corrupted or unreadable.",
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


async def save_validated_upload(file: UploadFile) -> Tuple[str, Path, str]:
    """
    Validate uploaded document at the API boundary and stage into an isolated temp directory.
    Returns (temp_dir, temp_path, safe_filename). Caller is responsible for deleting temp_dir.
    """
    safe_name = sanitize_upload_filename(file.filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes received).",
        )
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=_HTTP_413,
            detail=f"File exceeds maximum limit of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    if not verify_magic_bytes(content[:32], ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File signature does not match declared '{ext}' format.",
        )

    _validate_document_structure(content, ext)

    temp_dir = tempfile.mkdtemp(prefix="docuforge_")
    temp_path = Path(temp_dir) / safe_name
    try:
        temp_path.write_bytes(content)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return temp_dir, temp_path, safe_name


async def run_document_task(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Execute blocking document/CV/OCR work off the asyncio event loop with clean error mapping."""
    try:
        return await run_in_threadpool(fn, *args, **kwargs)
    except HTTPException:
        raise
    except (IndexError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document or page parameters.") from exc
