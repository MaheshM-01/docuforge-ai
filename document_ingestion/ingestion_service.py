"""
Universal AI Document Intelligence Platform — Master Ingestion Gateway
Orchestrates multi-format file validation, SHA-256 deduplication, multi-page splitting,
Laplacian quality gate auditing, and secure storage management.
"""

import os
import re
import uuid
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Tuple
from PIL import Image, ImageSequence

from configs.settings import settings
from configs.logging_config import logger
from document_ingestion.models import (
    SupportedFormat,
    IngestionStatus,
    QualityVerdict,
    DocumentMetadata,
    IngestedPage,
    IngestionResult,
)
from document_ingestion.quality_gate import QualityGateEngine
from document_ingestion.pdf_processor import PDFProcessor


class DocumentIngestionService:
    # Magic bytes for strict format validation
    MAGIC_SIGNATURES: Dict[str, bytes] = {
        "pdf": b"%PDF-",
        "png": b"\x89PNG\r\n\x1a\n",
        "jpeg": b"\xff\xd8\xff",
        "bmp": b"BM",
        "tiff_le": b"II*\x00",
        "tiff_be": b"MM\x00*",
    }

    def __init__(
        self,
        upload_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        max_size_mb: Optional[int] = None
    ):
        self.upload_dir = upload_dir or settings.UPLOAD_DIR
        self.processed_dir = processed_dir or settings.PROCESSED_DIR
        self.max_size_bytes = (max_size_mb or settings.MAX_UPLOAD_SIZE_MB) * 1024 * 1024

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.quality_gate = QualityGateEngine()
        self.pdf_processor = PDFProcessor(target_dpi=settings.TARGET_PREPROCESS_DPI)

        # In-memory SHA-256 registry for duplicate detection
        self._hash_registry: Dict[str, str] = {}

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Computes the SHA-256 cryptographic hash of a file."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """
        Sanitizes input filename to prevent directory traversal and filesystem attacks.
        Strips path components, non-ASCII characters, and limits length.
        """
        clean = Path(filename).name
        clean = re.sub(r'[^a-zA-Z0-9_.-]', '_', clean)
        clean = re.sub(r'_+', '_', clean)
        if len(clean) > 120:
            stem, ext = os.path.splitext(clean)
            clean = stem[:110] + ext
        return clean or "document_upload"

    def detect_format(self, file_path: Path) -> Tuple[Optional[SupportedFormat], Optional[str]]:
        """
        Validates file extension and magic byte headers to distinguish supported formats,
        corrupted files, and unsupported file types.
        """
        if not file_path.exists() or file_path.stat().st_size == 0:
            return None, "File is empty or does not exist"

        ext = file_path.suffix.lower().lstrip(".")
        supported_exts = {f.value for f in SupportedFormat}
        if ext not in supported_exts:
            return None, f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(supported_exts))}"

        with open(file_path, "rb") as f:
            header = f.read(16)

        # 1. PDF Check
        if ext == "pdf":
            if header.startswith(self.MAGIC_SIGNATURES["pdf"]):
                return SupportedFormat.PDF, None
            return None, "Corrupted PDF file: invalid %PDF header signature"

        # 2. PNG Check
        if ext == "png":
            if header.startswith(self.MAGIC_SIGNATURES["png"]):
                return SupportedFormat.PNG, None
            return None, "Corrupted PNG file: invalid PNG header signature"

        # 3. JPEG Check
        if ext in ["jpg", "jpeg"]:
            if header.startswith(self.MAGIC_SIGNATURES["jpeg"]):
                return SupportedFormat.JPEG, None
            return None, "Corrupted JPEG file: invalid SOI header signature"

        # 4. TIFF Check
        if ext in ["tiff", "tif"]:
            if header.startswith(self.MAGIC_SIGNATURES["tiff_le"]) or header.startswith(self.MAGIC_SIGNATURES["tiff_be"]):
                return SupportedFormat.TIFF, None
            return None, "Corrupted TIFF file: invalid TIFF byte order signature"

        # 5. BMP Check
        if ext == "bmp":
            if header.startswith(self.MAGIC_SIGNATURES["bmp"]):
                return SupportedFormat.BMP, None
            return None, "Corrupted BMP file: invalid BM header signature"

        # Extension fallback check with PIL validation
        try:
            with Image.open(file_path) as img:
                fmt = img.format.lower()
                if fmt in ["jpeg", "jpg"]:
                    return SupportedFormat.JPEG, None
                elif fmt == "png":
                    return SupportedFormat.PNG, None
                elif fmt == "bmp":
                    return SupportedFormat.BMP, None
                elif fmt in ["tiff", "tif"]:
                    return SupportedFormat.TIFF, None
        except Exception as e:
            return None, f"Corrupted image stream: {str(e)}"

        return None, f"Unsupported or unreadable file format '{ext}'"

    def ingest_single_file(
        self,
        source_path: Union[str, Path],
        original_filename: Optional[str] = None
    ) -> IngestionResult:
        """
        Master ingestion pipeline for a single document.
        Validates format, checks file size, deduplicates, demuxes pages, and audits quality.
        """
        t0 = time.perf_counter()
        src = Path(source_path)
        orig_name = original_filename or src.name
        safe_name = self.sanitize_filename(orig_name)
        doc_id = str(uuid.uuid4())

        # 1. Size Validation
        file_size = src.stat().st_size
        if file_size > self.max_size_bytes:
            return IngestionResult(
                document_id=doc_id,
                original_filename=orig_name,
                sanitized_filename=safe_name,
                status=IngestionStatus.REJECTED,
                metadata=DocumentMetadata(
                    sha256_hash="",
                    file_size_bytes=file_size,
                    mime_type="application/octet-stream",
                    detected_format=SupportedFormat.PDF,
                    page_count=0
                ),
                overall_quality_verdict=QualityVerdict.REQUEST_REUPLOAD,
                rejection_reason=f"File size exceeds maximum limit of {self.max_size_bytes // (1024*1024)} MB",
                processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)
            )

        # 2. Format & Corruption Validation
        detected_fmt, err_msg = self.detect_format(src)
        if not detected_fmt:
            return IngestionResult(
                document_id=doc_id,
                original_filename=orig_name,
                sanitized_filename=safe_name,
                status=IngestionStatus.CORRUPTED if "corrupt" in str(err_msg) else IngestionStatus.UNSUPPORTED,
                metadata=DocumentMetadata(
                    sha256_hash="",
                    file_size_bytes=file_size,
                    mime_type="application/octet-stream",
                    detected_format=SupportedFormat.PDF,
                    page_count=0
                ),
                overall_quality_verdict=QualityVerdict.REQUEST_REUPLOAD,
                rejection_reason=err_msg,
                processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)
            )

        # 3. Cryptographic Hash & Duplicate Check
        file_hash = self.compute_sha256(src)
        is_duplicate = file_hash in self._hash_registry
        if not is_duplicate:
            self._hash_registry[file_hash] = doc_id

        # 4. Secure Storage Setup
        doc_storage_dir = self.upload_dir / doc_id
        doc_processed_dir = self.processed_dir / doc_id
        doc_storage_dir.mkdir(parents=True, exist_ok=True)
        doc_processed_dir.mkdir(parents=True, exist_ok=True)

        stored_file_path = doc_storage_dir / safe_name
        if src != stored_file_path:
            import shutil
            shutil.copy2(src, stored_file_path)

        # 5. Page Extraction & Multi-Page Demuxing
        pages: List[IngestedPage] = []
        pdf_title, pdf_author = None, None
        has_vector_overall = False

        if detected_fmt == SupportedFormat.PDF:
            # Validate PDF structure with PyMuPDF
            is_valid_pdf, pdf_err = self.pdf_processor.validate_pdf(stored_file_path)
            if not is_valid_pdf:
                return IngestionResult(
                    document_id=doc_id,
                    original_filename=orig_name,
                    sanitized_filename=safe_name,
                    status=IngestionStatus.CORRUPTED,
                    metadata=DocumentMetadata(
                        sha256_hash=file_hash,
                        file_size_bytes=file_size,
                        mime_type="application/pdf",
                        detected_format=SupportedFormat.PDF,
                        page_count=0
                    ),
                    overall_quality_verdict=QualityVerdict.REQUEST_REUPLOAD,
                    rejection_reason=pdf_err,
                    processing_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)
                )

            pdf_meta = self.pdf_processor.extract_pdf_metadata(stored_file_path)
            pdf_title = pdf_meta["title"]
            pdf_author = pdf_meta["author"]
            has_vector_overall = pdf_meta["has_vector_text"]

            # Split pages into high-DPI images
            rendered_pages = self.pdf_processor.split_and_render_pages(
                stored_file_path,
                doc_processed_dir
            )

            for p_info in rendered_pages:
                q_eval = self.quality_gate.assess_quality(
                    p_info["image_path"],
                    estimated_dpi=settings.TARGET_PREPROCESS_DPI
                )
                pages.append(IngestedPage(
                    page_number=p_info["page_number"],
                    image_path=p_info["image_path"],
                    thumbnail_path=p_info["thumbnail_path"],
                    quality_assessment=q_eval,
                    has_vector_text=p_info["has_vector_text"],
                    char_count=p_info["char_count"]
                ))

        elif detected_fmt in [SupportedFormat.TIFF, SupportedFormat.TIF]:
            # Multi-page TIFF support
            with Image.open(stored_file_path) as tiff_img:
                for idx, frame in enumerate(ImageSequence.Iterator(tiff_img)):
                    page_no = idx + 1
                    page_rgb = frame.convert("RGB")
                    page_img_path = doc_processed_dir / f"page_{page_no}.png"
                    thumb_path = doc_processed_dir / f"thumb_page_{page_no}.png"

                    page_rgb.save(page_img_path, "PNG")
                    page_rgb.thumbnail((200, 200))
                    page_rgb.save(thumb_path, "PNG")

                    # Quality Audit
                    q_eval = self.quality_gate.assess_quality(page_img_path)
                    pages.append(IngestedPage(
                        page_number=page_no,
                        image_path=page_img_path,
                        thumbnail_path=thumb_path,
                        quality_assessment=q_eval,
                        has_vector_text=False,
                        char_count=0
                    ))

        else:
            # Single Image (JPG, PNG)
            with Image.open(stored_file_path) as img:
                img_rgb = img.convert("RGB")
                page_img_path = doc_processed_dir / "page_1.png"
                thumb_path = doc_processed_dir / "thumb_page_1.png"

                img_rgb.save(page_img_path, "PNG")
                img_rgb.thumbnail((200, 200))
                img_rgb.save(thumb_path, "PNG")

                # DPI Detection from EXIF / Image info
                dpi_tuple = img.info.get("dpi", (300, 300))
                est_dpi = int(dpi_tuple[0]) if isinstance(dpi_tuple, tuple) else 300

                q_eval = self.quality_gate.assess_quality(page_img_path, estimated_dpi=est_dpi)
                pages.append(IngestedPage(
                    page_number=1,
                    image_path=page_img_path,
                    thumbnail_path=thumb_path,
                    quality_assessment=q_eval,
                    has_vector_text=False,
                    char_count=0
                ))

        # 6. Synthesize Overall Quality Decision
        page_verdicts = [p.quality_assessment.verdict for p in pages]
        if any(v == QualityVerdict.REQUEST_REUPLOAD for v in page_verdicts):
            overall_verdict = QualityVerdict.REQUEST_REUPLOAD
        elif any(v == QualityVerdict.AUTO_ENHANCE_RETRY for v in page_verdicts):
            overall_verdict = QualityVerdict.AUTO_ENHANCE_RETRY
        elif any(v == QualityVerdict.ESCALATE_MANUAL_REVIEW for v in page_verdicts):
            overall_verdict = QualityVerdict.ESCALATE_MANUAL_REVIEW
        else:
            overall_verdict = QualityVerdict.PROCEED

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(f"Ingested {orig_name} ({len(pages)} pages, Verdict: {overall_verdict.value}) in {elapsed} ms")

        mime_map = {
            SupportedFormat.PDF: "application/pdf",
            SupportedFormat.PNG: "image/png",
            SupportedFormat.JPEG: "image/jpeg",
            SupportedFormat.JPG: "image/jpeg",
            SupportedFormat.TIFF: "image/tiff",
            SupportedFormat.TIF: "image/tiff",
        }

        return IngestionResult(
            document_id=doc_id,
            original_filename=orig_name,
            sanitized_filename=safe_name,
            status=IngestionStatus.DUPLICATE if is_duplicate else IngestionStatus.PROCESSED,
            metadata=DocumentMetadata(
                sha256_hash=file_hash,
                file_size_bytes=file_size,
                mime_type=mime_map.get(detected_fmt, "application/octet-stream"),
                detected_format=detected_fmt,
                page_count=len(pages),
                has_vector_text=has_vector_overall,
                is_duplicate=is_duplicate,
                pdf_title=pdf_title,
                pdf_author=pdf_author
            ),
            pages=pages,
            overall_quality_verdict=overall_verdict,
            processing_latency_ms=elapsed
        )

    def ingest_batch(
        self,
        file_paths: List[Union[str, Path]]
    ) -> List[IngestionResult]:
        """Processes multiple uploaded files in batch."""
        results: List[IngestionResult] = []
        for fp in file_paths:
            res = self.ingest_single_file(fp)
            results.append(res)
        return results
