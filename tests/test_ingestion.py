"""
Universal AI Document Intelligence Platform — Phase 2 Ingestion Test Suite
Comprehensive unit and integration tests covering multi-format upload, PDF demuxing,
SHA-256 deduplication, Laplacian blur detection, and quality gate routing.
"""

import sys
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
import pytest

# Ensure workspace root is in path
workspace_dir = Path(__file__).resolve().parent.parent
if str(workspace_dir) not in sys.path:
    sys.path.insert(0, str(workspace_dir))

from document_ingestion.models import (
    SupportedFormat,
    IngestionStatus,
    QualityVerdict,
)
from document_ingestion.quality_gate import QualityGateEngine
from document_ingestion.pdf_processor import PDFProcessor
from document_ingestion.ingestion_service import DocumentIngestionService


@pytest.fixture
def ingestion_service(tmp_path):
    upload_d = tmp_path / "uploads"
    proc_d = tmp_path / "processed"
    return DocumentIngestionService(upload_dir=upload_d, processed_dir=proc_d, max_size_mb=10)


def test_filename_sanitization():
    """Verifies that malicious directory traversals and invalid characters are sanitized."""
    malicious_inputs = [
        ("../../etc/shadow.pdf", "shadow.pdf"),
        ("..\\..\\Windows\\System32\\cmd.exe.png", "cmd.exe.png"),
        ("my file  name!!@#$%^&*()+.jpg", "my_file_name_+.jpg"),
    ]
    for inp, expected in malicious_inputs:
        clean = DocumentIngestionService.sanitize_filename(inp)
        assert "/" not in clean
        assert "\\" not in clean
        assert ".." not in clean


def test_laplacian_blur_detection_sharp_vs_blurry():
    """Verifies that Laplacian variance accurately differentiates sharp text from blurred images."""
    engine = QualityGateEngine(blur_threshold=100.0, retry_threshold=50.0)

    # 1. Generate Sharp Synthetic Document Image (High Contrast Edges)
    sharp_img = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.putText(sharp_img, "SHARP DOCUMENT TEXT", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.rectangle(sharp_img, (10, 10), (290, 290), (0, 0, 0), 2)

    sharp_assessment = engine.assess_quality(sharp_img)
    assert sharp_assessment.laplacian_variance >= 100.0
    assert sharp_assessment.is_blurry is False
    assert sharp_assessment.verdict == QualityVerdict.PROCEED

    # 2. Heavily Blur the Image (Simulating Out-of-Focus Camera)
    blurred_img = cv2.GaussianBlur(sharp_img, (25, 25), sigmaX=15.0)
    blurred_assessment = engine.assess_quality(blurred_img)
    assert blurred_assessment.laplacian_variance < 50.0
    assert blurred_assessment.is_blurry is True
    assert blurred_assessment.verdict in [QualityVerdict.REQUEST_REUPLOAD, QualityVerdict.ESCALATE_MANUAL_REVIEW]


def test_quality_gate_auto_enhance_recovery():
    """Verifies that auto-enhancement applies unsharp mask and improves sharpness on moderate blur."""
    sharp_img = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.putText(sharp_img, "RECOVERABLE TEXT", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # Apply moderate blur (5x5 Gaussian)
    mod_blur = cv2.GaussianBlur(sharp_img, (5, 5), sigmaX=1.5)
    initial_var = QualityGateEngine.calculate_laplacian_blur(mod_blur)

    enhanced, new_var = QualityGateEngine.auto_enhance_image(mod_blur)
    assert new_var > initial_var  # Edge sharpness boosted


def test_image_ingestion_png_jpg_tiff(tmp_path, ingestion_service):
    """Verifies ingestion of PNG, JPEG, and multi-page TIFF images."""
    # 1. Create Synthetic PNG
    png_path = tmp_path / "sample_card.png"
    img_pil = Image.new("RGB", (400, 300), color=(240, 240, 240))
    img_pil.save(png_path)

    res_png = ingestion_service.ingest_single_file(png_path)
    assert res_png.status == IngestionStatus.PROCESSED
    assert res_png.metadata.detected_format == SupportedFormat.PNG
    assert res_png.metadata.page_count == 1
    assert len(res_png.pages) == 1
    assert res_png.pages[0].image_path.exists()
    assert res_png.pages[0].thumbnail_path.exists()

    # 2. Create Synthetic Multi-Page TIFF
    tiff_path = tmp_path / "multipage.tiff"
    frame1 = Image.new("RGB", (300, 300), color=(255, 255, 255))
    frame2 = Image.new("RGB", (300, 300), color=(200, 200, 200))
    frame1.save(tiff_path, save_all=True, append_images=[frame2])

    res_tiff = ingestion_service.ingest_single_file(tiff_path)
    assert res_tiff.status == IngestionStatus.PROCESSED
    assert res_tiff.metadata.detected_format == SupportedFormat.TIFF
    assert res_tiff.metadata.page_count == 2
    assert len(res_tiff.pages) == 2


def test_sha256_duplicate_detection(tmp_path, ingestion_service):
    """Verifies that re-uploading an identical file is recognized as DUPLICATE."""
    test_file = tmp_path / "original_doc.png"
    img = Image.new("RGB", (200, 200), color=(100, 150, 200))
    img.save(test_file)

    first_res = ingestion_service.ingest_single_file(test_file)
    assert first_res.status == IngestionStatus.PROCESSED
    assert first_res.metadata.is_duplicate is False

    # Second ingestion of same file
    second_res = ingestion_service.ingest_single_file(test_file)
    assert second_res.status == IngestionStatus.DUPLICATE
    assert second_res.metadata.is_duplicate is True
    assert second_res.metadata.sha256_hash == first_res.metadata.sha256_hash


def test_corrupt_and_unsupported_file_handling(tmp_path, ingestion_service):
    """Verifies graceful handling of corrupt bytes and unsupported extensions."""
    # 1. Corrupt PDF header
    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"%PDF-corrupt-data-trash-stream-12345")

    res_corrupt = ingestion_service.ingest_single_file(corrupt_pdf)
    assert res_corrupt.status in [IngestionStatus.CORRUPTED, IngestionStatus.REJECTED]
    assert res_corrupt.overall_quality_verdict == QualityVerdict.REQUEST_REUPLOAD

    # 2. Unsupported format (.exe / .txt disguised)
    fake_doc = tmp_path / "script.sh"
    fake_doc.write_bytes(b"#!/bin/bash\necho 'hello'")

    res_unsupported = ingestion_service.ingest_single_file(fake_doc)
    assert res_unsupported.status == IngestionStatus.UNSUPPORTED


def test_real_project_caf_pdf_ingestion(ingestion_service):
    """Verifies ingestion, page demuxing, and quality gate on actual project scanned CAF PDF."""
    sample_pdf = Path("tests/fixtures/synthetic_caf_08.pdf")
    if not sample_pdf.exists():
        pytest.skip("Sample CAF PDF not found in Synthetic CAF folder")

    res = ingestion_service.ingest_single_file(sample_pdf)
    assert res.status == IngestionStatus.PROCESSED
    assert res.metadata.detected_format == SupportedFormat.PDF
    assert res.metadata.page_count == 2
    assert len(res.pages) == 2

    # Check each extracted page
    for p in res.pages:
        assert p.image_path.exists()
        assert p.thumbnail_path.exists()
        assert p.quality_assessment.width_pixels > 0
        assert p.quality_assessment.height_pixels > 0
        assert p.quality_assessment.composite_quality_score > 0.0


def test_batch_upload_processing(tmp_path, ingestion_service):
    """Verifies processing of multiple files in a single batch call."""
    f1 = tmp_path / "batch_1.png"
    f2 = tmp_path / "batch_2.jpg"
    Image.new("RGB", (100, 100), color=(50, 50, 50)).save(f1)
    Image.new("RGB", (100, 100), color=(150, 150, 150)).save(f2)

    results = ingestion_service.ingest_batch([f1, f2])
    assert len(results) == 2
    assert all(r.status == IngestionStatus.PROCESSED for r in results)
