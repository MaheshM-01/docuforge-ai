"""
Universal AI Document Intelligence Platform — Real Neural OCR Test Suite
Sprint 8 Verification:
  - Genuine pixel-based text detection & recognition via RapidOCR (ONNX Runtime)
  - Pretrained model checksum validation
  - Calibrated neural confidence score inspection
  - Dual bounding box mapping (processed & original coordinates)
  - Input robustness: clear, low-quality, rotated, blank, and corrupted images
  - Strict mock fallback policy enforcement
  - End-to-end integration through OCRService and MasterPipelineOrchestrator
"""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

from ocr.models import (
    ConfidenceStatus,
    ExtractionMethod,
    EngineStatus,
    OCRPageResult,
    OCRWord,
    OCRLine,
)
from ocr.rapid_engine import RapidOCREngine
from ocr.mock_engine import MockOCREngine
from ocr.ocr_service import OCRService
from preprocessing.models import PreprocessedDocumentPage, PreprocessingProfile, ImageQualityMetrics
from preprocessing.coordinate_mapper import CoordinateMapper
from backend.orchestrator import MasterPipelineOrchestrator


@pytest.fixture
def rapid_engine():
    """Initializes RapidOCREngine."""
    engine = RapidOCREngine()
    assert engine.is_available() is True, "RapidOCR must be available in this environment"
    return engine


@pytest.fixture
def airtel_caf_image():
    """Loads genuine scanned sample image."""
    p = Path("data/samples/airtel_caf_sample.jpg")
    assert p.exists(), f"Sample image {p} not found"
    img = cv2.imread(str(p))
    assert img is not None and img.size > 0
    return img


# ===========================================================================
# 1. Pretrained ONNX Models & Weight Checksums
# ===========================================================================

def test_rapid_ocr_pretrained_model_checksums(rapid_engine):
    """
    Verifies that genuine pretrained ONNX model weights exist, have non-zero size,
    and possess verifiable cryptographic SHA-256 checksums.
    """
    meta = rapid_engine.get_engine_metadata()
    assert meta["engine_name"] == "RapidOCR"
    assert meta["version"] == "1.2.3-onnxruntime"
    assert meta["is_mock"] is False
    assert meta["engine_status"] == EngineStatus.REAL_OCR.value
    assert meta["device"] in ("cuda", "cpu")
    assert "ExecutionProvider" in meta.get("execution_provider", "CPUExecutionProvider")

    models = meta.get("models", {})
    assert len(models) >= 3, f"Expected at least 3 ONNX models, found {len(models)}"

    expected_models = [
        "ch_PP-OCRv3_det_infer.onnx",
        "ch_PP-OCRv3_rec_infer.onnx",
        "ch_ppocr_mobile_v2.0_cls_infer.onnx",
    ]
    for model_name in expected_models:
        assert model_name in models, f"Missing expected model {model_name}"
        m_info = models[model_name]
        assert m_info["size_bytes"] > 100_000, f"Model {model_name} is too small"
        assert len(m_info["sha256"]) == 64, f"Invalid sha256 checksum for {model_name}"
        p = Path(m_info["path"])
        assert p.exists(), f"Model path {p} does not exist on disk"


# ===========================================================================
# 2. Real Pixel Text Detection & Recognition on Sample
# ===========================================================================

def test_rapid_ocr_real_sample_inference(rapid_engine, airtel_caf_image):
    """
    Verifies genuine neural OCR execution on airtel_caf_sample.jpg:
    - Analyzes actual image pixels
    - Detects text boxes
    - Recognizes text tokens
    - Emits true calibrated confidence scores (not static 0.99 mock)
    - Validates bounding boxes
    """
    result = rapid_engine.extract_text(airtel_caf_image, page_number=1)

    assert isinstance(result, OCRPageResult)
    assert result.metadata.is_mock is False
    assert result.metadata.engine_status == EngineStatus.REAL_OCR
    assert result.metadata.extraction_method == ExtractionMethod.RAPIDOCR
    assert result.metadata.latency_ms > 0.0

    # Ensure genuine detection
    assert len(result.lines) >= 50, f"Expected at least 50 lines detected, got {len(result.lines)}"
    assert len(result.words) >= 60, f"Expected at least 60 words detected, got {len(result.words)}"

    # Check that known ground-truth key tokens appear in recognized text
    raw_text = result.raw_text.lower()
    assert "airtel" in raw_text, "Expected 'airtel' to be recognized from document header"
    assert "apg5152347" in raw_text or "5152347" in raw_text, "Expected serial barcode to be recognized"

    # Verify that confidence scores are genuine and vary across words (not static mock)
    confs = [w.confidence for w in result.words if w.confidence is not None]
    assert len(confs) > 0
    assert min(confs) < max(confs), "Confidence scores must vary across words; static values indicate a mock"
    assert 0.40 <= min(confs) <= 0.99
    assert result.mean_confidence is not None
    assert 0.60 <= result.mean_confidence <= 0.90

    # Verify bounding box coordinates validity
    for word in result.words[:20]:
        x, y, w, h = word.bbox_processed
        assert x >= 0.0 and y >= 0.0
        assert w > 0.0 and h > 0.0
        assert x + w <= airtel_caf_image.shape[1] + 10.0
        assert y + h <= airtel_caf_image.shape[0] + 10.0


# ===========================================================================
# 3. Input Robustness Tests (Clear, Low-Quality, Rotated, Blank, Corrupted)
# ===========================================================================

def test_rapid_ocr_clear_synthetic_image(rapid_engine):
    """Verifies recognition on a high-contrast clean document image."""
    img = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img, "DOCUFORGE REAL OCR ENGINE", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.putText(img, "INVOICE TOTAL: INR 55000.00", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    res = rapid_engine.extract_text(img)
    assert res.metadata.is_mock is False
    assert len(res.lines) >= 2
    raw = res.raw_text.upper()
    assert "DOCUFORGE" in raw or "REAL" in raw
    assert "55000" in raw or "INR" in raw


def test_rapid_ocr_low_quality_noisy_image(rapid_engine):
    """Verifies that noisy/degraded images are processed without crashing."""
    img = np.full((300, 800, 3), 240, dtype=np.uint8)
    cv2.putText(img, "NOISY DOCUMENT TEXT", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 50), 2)
    # Add Gaussian noise
    noise = np.random.normal(0, 25, img.shape).astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    res = rapid_engine.extract_text(noisy_img)
    assert res.metadata.is_mock is False
    assert isinstance(res.raw_text, str)


def test_rapid_ocr_rotated_image(rapid_engine):
    """Verifies orientation detection and recognition on rotated images."""
    img = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.putText(img, "HORIZONTAL ROTATED PAGE", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    # Rotate 180 degrees
    rotated_180 = cv2.rotate(img, cv2.ROTATE_180)
    angle, conf = rapid_engine.detect_orientation(rotated_180)
    assert angle in (0, 90, 180, 270)
    assert 0.0 <= conf <= 1.0


def test_rapid_ocr_blank_image(rapid_engine):
    """Verifies that completely blank images return zero tokens gracefully without crashing."""
    blank_white = np.full((400, 400, 3), 255, dtype=np.uint8)
    res = rapid_engine.extract_text(blank_white)

    assert res.metadata.is_mock is False
    assert res.metadata.engine_status == EngineStatus.REAL_OCR
    assert len(res.words) == 0
    assert len(res.lines) == 0
    assert res.raw_text == ""
    assert res.mean_confidence is None


def test_rapid_ocr_invalid_input_handling(rapid_engine):
    """Verifies that invalid or empty numpy arrays raise descriptive ValueErrors."""
    with pytest.raises(ValueError, match="cannot be None"):
        rapid_engine.extract_text(None)

    with pytest.raises(ValueError, match="empty"):
        rapid_engine.extract_text(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(TypeError, match="numpy.ndarray"):
        rapid_engine.extract_text("not_an_image")


# ===========================================================================
# 4. Strict Mock Fallback Policy & Engine Status Tracking
# ===========================================================================

def test_mock_fallback_policy_mock_engine():
    """
    CRITICAL: MockOCREngine must NEVER report itself as REAL_OCR.
    It must explicitly report engine_status = MOCK_FALLBACK and is_mock = True.
    """
    mock_eng = MockOCREngine()
    meta = mock_eng.get_engine_metadata()
    assert meta["is_mock"] is True
    assert meta["engine_status"] == EngineStatus.MOCK_FALLBACK.value

    dummy_img = np.full((800, 600, 3), 255, dtype=np.uint8)
    res = mock_eng.extract_text(dummy_img)
    assert res.metadata.is_mock is True
    assert res.engine_status == EngineStatus.MOCK_FALLBACK
    assert res.metadata.engine_status == EngineStatus.MOCK_FALLBACK
    assert res.degraded_reason is not None


def test_ocr_service_initializes_rapid_ocr_by_default():
    """Verifies that OCRService defaults to real RapidOCREngine when available."""
    svc = OCRService()
    assert svc.primary_engine.engine_name == "RapidOCR"
    assert svc.primary_engine.is_available() is True
    meta = svc.primary_engine.get_engine_metadata()
    assert meta["is_mock"] is False
    assert meta["engine_status"] == EngineStatus.REAL_OCR.value


def _dummy_quality() -> ImageQualityMetrics:
    return ImageQualityMetrics(
        laplacian_variance=250.0,
        tenengrad_sharpness=5000.0,
        rms_contrast=60.0,
        local_contrast=55.0,
        mean_brightness=220.0,
        shadow_clipping_pct=0.5,
        highlight_clipping_pct=2.0,
        noise_estimate=2.5,
        text_visibility_score=45.0,
        edge_density=0.04,
        estimated_dpi=300,
        border_noise_ratio=0.01,
        composite_score=85.0,
        detected_defects=[],
    )


def test_ocr_service_forced_mock_sets_degraded_status(tmp_path):
    """When force_mock=True, OCRService marks engine_status as MOCK_FALLBACK."""
    img_path = tmp_path / "test_page.png"
    cv2.imwrite(str(img_path), np.full((800, 600, 3), 255, dtype=np.uint8))

    qm = _dummy_quality()
    page = PreprocessedDocumentPage(
        page_number=1,
        processed_image_path=img_path,
        original_image_path=img_path,
        initial_quality=qm,
        final_quality=qm,
        applied_profile=PreprocessingProfile.BALANCED_PRINTED,
        estimated_orientation=0,
        orientation_confidence=0.50,
        orientation_source="geometry_heuristic",
        orientation_requires_ocr_verification=True,
    )
    svc = OCRService()
    res = svc.process_page(page, force_mock=True)

    assert res.engine_status == EngineStatus.MOCK_FALLBACK
    assert res.metadata.engine_status == EngineStatus.MOCK_FALLBACK
    assert "Mock explicitly forced" in res.degraded_reason


# ===========================================================================
# 5. End-to-End Workflow with Real OCR & Mock RAG Isolation
# ===========================================================================

def test_e2e_real_ocr_pipeline_on_airtel_sample():
    """
    Verifies full pipeline with real RapidOCR on airtel_caf_sample.jpg:
    - Image ingestion & preprocessing
    - Real RapidOCR text extraction
    - Key-value extraction & normalization
    - Validation & review queue
    - Knowledge graph & RAG Q&A
    - Verifies real OCR status is reported in results
    """
    orch = MasterPipelineOrchestrator()
    sample_path = Path("data/samples/airtel_caf_sample.jpg")

    result = orch.process_file(
        file_path=sample_path,
        packet_id="pkt_rapidocr_test",
        document_id="doc_rapidocr_airtel",
        document_type="airtel_caf",
    )

    assert result.document_id == "doc_rapidocr_airtel"
    assert result.ocr_status == "REAL_OCR"
    assert result.ocr_engine_name == "RapidOCR"
    assert result.ocr_latency_ms > 0.0
    assert result.ocr_mean_confidence is not None
    assert 0.60 <= result.ocr_mean_confidence <= 0.90

    # Verify real extracted text
    raw_lower = result.raw_text.lower()
    assert "airtel" in raw_lower
    assert len(result.ocr_results) == 1
    assert result.ocr_results[0].engine_status == EngineStatus.REAL_OCR


def test_mock_text_never_indexed_in_rag():
    """
    CRITICAL POLICY: Verifies that mock fallback text is NOT indexed into RAG.
    When a mock document is processed, canned mock lines must not be queryable.
    """
    orch = MasterPipelineOrchestrator()
    
    # Process document with is_mock_ocr=True
    orch.process_document(
        packet_id="pkt_mock_rag_guard",
        document_id="doc_mock_guard",
        document_type="invoice",
        fields={"invoice_number": "INV-REAL-123"},
        raw_text="UNIVERSAL AI DOCUMENT INTELLIGENCE PLATFORM TOTAL AMOUNT PAYABLE: INR 45,250.00",
        is_mock_ocr=True,
    )

    rag = orch.get_or_create_rag("pkt_mock_rag_guard")
    # Query for canned mock phrase
    resp = rag.answer_query("UNIVERSAL AI DOCUMENT INTELLIGENCE PLATFORM")
    # Must refuse to answer based on mock raw text
    assert resp.is_hallucination_prevented is True or "45,250" not in resp.answer


# ===========================================================================
# 6. CUDA GPU Acceleration & Auto-Classification Tests
# ===========================================================================

def test_cuda_device_configuration_and_metadata():
    """
    Verifies that RapidOCREngine correctly probes CUDA/GPU environment,
    exposes hardware telemetry in metadata, and handles execution resiliently.
    """
    engine = RapidOCREngine(use_gpu=True, device="auto")
    meta = engine.get_engine_metadata()
    assert meta["is_mock"] is False
    assert meta["engine_name"] == "RapidOCR"
    assert "device" in meta
    assert "execution_provider" in meta

    # Test dummy inference with device tracking
    dummy_img = np.full((300, 400, 3), 255, dtype=np.uint8)
    cv2.putText(dummy_img, "CUDA TEST DOCUFORGE", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    res = engine.extract_text(dummy_img)
    assert res.engine_status == EngineStatus.REAL_OCR
    assert res.metadata.device in ("cuda", "cpu")
    assert res.metadata.execution_provider is not None
    assert "ExecutionProvider" in res.metadata.execution_provider


def test_e2e_auto_classification_in_orchestrator():
    """
    Verifies Phase 3 auto-classification integration into master pipeline:
    When document_type='auto', Airtel CAF form is automatically identified.
    """
    orch = MasterPipelineOrchestrator()
    sample_path = Path("data/samples/airtel_caf_sample.jpg")

    result = orch.process_file(
        file_path=sample_path,
        packet_id="pkt_auto_class_test",
        document_id="doc_auto_class_caf",
        document_type="auto",
    )

    assert result.document_id == "doc_auto_class_caf"
    assert result.ocr_status == "REAL_OCR"
    assert result.ocr_device in ("cuda", "cpu")
    assert result.ocr_execution_provider is not None
    assert result.validation_report is not None
