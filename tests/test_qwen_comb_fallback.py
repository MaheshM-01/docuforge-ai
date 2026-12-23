"""
DocuForge AI — Stage 2B Focused Tests: Localized Qwen2-VL-2B Handwriting ROI Fallback
=====================================================================================
Verifies:
1. Explicit unresolved comb criteria (illegible, partial '?', low conf, CJK mojibake).
2. Page 1 customer-name comb ROI gating & geometry (skips resolved >=0.78 forms; never sends full pages).
3. Preservation of original RapidOCR/CombCharacterRecognizer scores & candidates (separate candidate emission).
4. Conservative validation (Qwen output <= 0.76 keeps ambiguous names NEEDS_REVIEW / never forces VERIFIED).
5. Graceful degradation when Qwen is unavailable, raises, or hits per-document ROI budget.
6. Local offline cache resolution & shared singleton model reuse (no duplicate loading).
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from extraction.name_engine import UniversalCustomerNameEngine
from handwriting.htr_engine import HandwritingRecognitionEngine
from handwriting.models import HandwrittenFieldResult, HandwritingType, StrokeQuality
from handwriting.qwen_comb_fallback import (
    CONSERVATIVE_QWEN_ROI_CONFIDENCE,
    QwenCombFallbackRunner,
    is_comb_field_unresolved,
    locate_unresolved_customer_name_comb_roi,
)
from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine


def _make_blank_comb_page(w: int = 1600, h: int = 2400) -> np.ndarray:
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    # Draw dark simulated handwriting strokes in name comb row y=510..560, x=260..900
    cv2.rectangle(img, (250, 505), (1400, 565), (40, 40, 40), 1)
    cv2.line(img, (280, 540), (420, 520), (10, 10, 140), 3)
    cv2.line(img, (440, 520), (760, 545), (10, 10, 140), 3)
    return img


class _MockAvailableVLM:
    def __init__(self, text: str = "R. RAVI", status: str = "extracted", conf: float = 0.74):
        self.text = text
        self.status = status
        self.conf = conf
        self.calls = []

    def is_available(self) -> bool:
        return True

    def transcribe_handwritten_comb_roi(self, crop_bgr, field_hint="customer_name", context_hint=""):
        self.calls.append({"shape": crop_bgr.shape, "field_hint": field_hint, "context_hint": context_hint})
        return {
            "text": self.text,
            "confidence": self.conf,
            "model_id": "Qwen/Qwen2-VL-2B-Instruct",
            "quantization": "bitsandbytes_nf4",
            "latency_ms": 123.4,
            "vram_allocated_mb": 4200.0,
            "peak_vram_mb": 4350.0,
            "crop_dimensions": {"width": int(crop_bgr.shape[1]), "height": int(crop_bgr.shape[0])},
            "status": self.status,
            "error": None,
        }


def test_unresolved_comb_criteria():
    ok_field = HandwrittenFieldResult(
        field_name="comb_1",
        recognized_text="9000000003",
        confidence=0.88,
        handwriting_type=HandwritingType.COMB_BOX,
        stroke_quality=StrokeQuality.CLEAR,
        is_legible=True,
    )
    assert is_comb_field_unresolved(ok_field) == (False, "resolved")

    cjk_field = HandwrittenFieldResult(
        field_name="comb_2",
        recognized_text="面豆金口二二",
        confidence=0.72,
        handwriting_type=HandwritingType.COMB_BOX,
        stroke_quality=StrokeQuality.CLEAR,
        is_legible=True,
    )
    assert is_comb_field_unresolved(cjk_field) == (True, "non_latin_mojibake_comb_output")

    partial_field = HandwrittenFieldResult(
        field_name="comb_3",
        recognized_text="AB?D",
        confidence=0.75,
        handwriting_type=HandwritingType.COMB_BOX,
        stroke_quality=StrokeQuality.FAINT,
        is_legible=True,
    )
    assert is_comb_field_unresolved(partial_field) == (True, "partial_illegible_comb_chars")

    low_field = HandwrittenFieldResult(
        field_name="comb_4",
        recognized_text="CLYA",
        confidence=0.28,
        handwriting_type=HandwritingType.COMB_BOX,
        stroke_quality=StrokeQuality.FAINT,
        is_legible=True,
    )
    assert is_comb_field_unresolved(low_field) == (True, "low_comb_ocr_confidence")


def test_customer_name_roi_skips_resolved_forms_and_never_sends_full_page():
    page = _make_blank_comb_page()
    kept = [
        SimpleNamespace(text="Customer's Name", confidence=0.88, bbox_processed=(70.0, 510.0, 150.0, 20.0)),
        SimpleNamespace(text="Father's Name", confidence=0.89, bbox_processed=(70.0, 580.0, 150.0, 20.0)),
    ]
    low = [
        SimpleNamespace(text="pu0adkiahkrom6a", confidence=0.36, bbox_processed=(300.0, 510.0, 550.0, 48.0)),
    ]

    # Resolved form candidate -> returns None (Qwen skipped)
    assert (
        locate_unresolved_customer_name_comb_roi(
            page,
            kept,
            low,
            existing_form_candidates=[
                {
                    "value": "Venkatesh Rao Malladi",
                    "page_number": 1,
                    "document_source": "form",
                    "ocr_confidence": 0.93,
                    "field_label": "Customer's Name",
                }
            ],
        )
        is None
    )

    # Unresolved form -> localized crop strictly bounded above Father's Name and << 20% of page
    roi = locate_unresolved_customer_name_comb_roi(page, kept, low, existing_form_candidates=[])
    assert roi is not None
    bx = roi["roi_bbox"]
    assert bx["x1"] >= 220.0
    assert bx["y2"] < 580.0
    assert (bx["y2"] - bx["y1"]) < page.shape[0] * 0.18
    assert roi["original_row_ocr"][0]["text"] == "pu0adkiahkrom6a"

    # Mock VLM receives ONLY the localized crop, never the full page
    mock_vlm = _MockAvailableVLM(text="puvada krishnamurthi")
    runner = QwenCombFallbackRunner(vlm_engine=mock_vlm, max_rois_per_document=1)
    q_res = runner.transcribe_roi(page, bx, field_hint="customer_name")
    assert len(mock_vlm.calls) == 1
    assert mock_vlm.calls[0]["shape"][0] == roi["crop_dimensions"]["height"]
    assert mock_vlm.calls[0]["shape"][1] == roi["crop_dimensions"]["width"]
    assert q_res["confidence"] <= CONSERVATIVE_QWEN_ROI_CONFIDENCE
    assert q_res["text"] == "puvada krishnamurthi"

    # Direct full-page bbox rejected cleanly before touching VLM
    oversized = runner.transcribe_roi(
        page,
        {"x1": 0, "y1": 0, "x2": float(page.shape[1]), "y2": float(page.shape[0])},
    )
    assert oversized["status"] == "skipped_oversized_roi"
    assert len(mock_vlm.calls) == 1


def test_comb_fallback_preserves_original_ocr_and_caps_budget():
    page = _make_blank_comb_page()
    mock_vlm = _MockAvailableVLM(text="9000000003", conf=0.92)
    runner = QwenCombFallbackRunner(vlm_engine=mock_vlm, max_rois_per_document=1)

    htr = HandwritingRecognitionEngine(enable_comb_qwen_fallback=True, comb_qwen_runner=runner)

    # Synthesize a comb box field with garbled RapidOCR output directly via monkeypatching comb_segmenter & recognizer
    fake_cell = SimpleNamespace(bbox_processed=(260.0, 510.0, 40.0, 45.0), crop_image=None)
    fake_comb = SimpleNamespace(field_id="comb_field_1", bbox_processed=(260.0, 510.0, 600.0, 45.0), cells=[fake_cell] * 8)
    orig_result = HandwrittenFieldResult(
        field_name="comb_field_1",
        recognized_text="面豆金口二二",
        confidence=0.22,
        handwriting_type=HandwritingType.COMB_BOX,
        stroke_quality=StrokeQuality.ILLEGIBLE,
        cell_confidences=[0.22] * 6,
        bbox={"x1": 260.0, "y1": 510.0, "x2": 860.0, "y2": 555.0},
        is_legible=False,
    )

    with (
        patch.object(htr.comb_segmenter, "detect_and_segment_combs", return_value=[fake_comb]),
        patch.object(htr.comb_recognizer, "recognize_comb_field", return_value=orig_result),
    ):
        out = htr.analyze_page_handwriting(page_img_bgr=page, ocr_lines=[], page_num=1, effective_dpi=72.0)

    hf = out["handwritten_fields"]["comb_field_1"]
    # Original RapidOCR/comb reading must NOT be silently overwritten
    assert hf.recognized_text == "面豆金口二二"
    assert hf.confidence == 0.22
    assert len(hf.fallback_candidates) == 1
    fc = hf.fallback_candidates[0]
    assert fc["value"] == "9000000003"
    assert fc["confidence"] == CONSERVATIVE_QWEN_ROI_CONFIDENCE
    assert fc["source_engine"] == "qwen2_vl_2b_roi"
    assert fc["model_id"] == "Qwen/Qwen2-VL-2B-Instruct"
    assert out["telemetry"].qwen_roi_fallback[0]["target_field"] == "comb_field_1"


def test_conservative_validation_keeps_ambiguous_qwen_output_needs_review():
    engine = UniversalCustomerNameEngine()
    res = engine.extract_and_validate(
        page_records=[
            {"page_number": 1, "lines": [], "low_confidence_lines": [], "width": 1600.0, "height": 2400.0},
            {"page_number": 2, "lines": [], "low_confidence_lines": [], "width": 1600.0, "height": 2400.0},
        ],
        doc_type="airtel_caf",
        parser_candidates=[
            {
                "value": "R. RAVI",
                "page_number": 2,
                "bounding_box": {"x1": 100.0, "y1": 200.0, "x2": 300.0, "y2": 230.0},
                "ocr_confidence": 0.8845,
                "association_confidence": 0.88,
                "field_label": "Elector's Name",
                "source_role": "identity_proof",
                "document_source": "proof",
                "extraction_method": "caf_proof_parser",
                "ocr_text": "R. RAVI",
            },
            {
                "value": "CLYA",
                "page_number": 1,
                "bounding_box": {"x1": 136.0, "y1": 624.0, "x2": 328.0, "y2": 663.0},
                "ocr_confidence": 0.2756,
                "association_confidence": 0.789,
                "field_label": "Name/85",
                "source_role": "labeled_kv",
                "document_source": "form",
                "extraction_method": "ocr_horizontal_neighbor",
                "ocr_text": "CLYA",
            },
            {
                "value": "R. RAVI",
                "page_number": 1,
                "bounding_box": {"x1": 133.0, "y1": 628.0, "x2": 1458.0, "y2": 678.0},
                "ocr_confidence": CONSERVATIVE_QWEN_ROI_CONFIDENCE,
                "association_confidence": 0.86,
                "field_label": "Name/85",
                "source_role": "labeled_kv",
                "document_source": "form",
                "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
                "ocr_text": "R. RAVI",
            },
        ],
    )
    assert res.validation_status.value != "VERIFIED"
    assert res.validation_status.value == "NEEDS_REVIEW"
    methods = {c.source.extraction_method for c in res.candidates}
    assert "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct" in methods
    assert "ocr_horizontal_neighbor" in methods
    assert "caf_proof_parser" in methods


def test_graceful_degradation_when_qwen_unavailable_or_fails():
    page = _make_blank_comb_page()
    roi = {"x1": 250.0, "y1": 505.0, "x2": 1400.0, "y2": 565.0}

    class _UnavailableVLM:
        def is_available(self) -> bool:
            return False

    runner_unavail = QwenCombFallbackRunner(vlm_engine=_UnavailableVLM())
    r1 = runner_unavail.transcribe_roi(page, roi)
    assert r1["status"] == "unavailable"
    assert r1["confidence"] == 0.0

    class _CrashingVLM:
        def is_available(self) -> bool:
            return True

        def transcribe_handwritten_comb_roi(self, **_kwargs):
            raise RuntimeError("Simulated CUDA OOM")

    # Runner wrapper catches unexpected inference exceptions without crashing caller
    runner_err = QwenCombFallbackRunner(vlm_engine=_CrashingVLM())
    r_err = runner_err.transcribe_roi(page, roi)
    assert r_err["status"] == "error"
    assert r_err["confidence"] == 0.0
    assert "CUDA OOM" in (r_err.get("error") or "")

    # Real LocalQwen2VLMEngine unavailable path cleanly returns structured error dict
    real_eng = LocalQwen2VLMEngine()
    with patch.object(real_eng, "is_available", return_value=False):
        r2 = real_eng.transcribe_handwritten_comb_roi(page[505:565, 250:1400])
        assert r2["status"] == "unavailable"
        assert r2["confidence"] == 0.0


def test_local_qwen_cache_snapshot_and_singleton_reuse():
    eng1 = LocalQwen2VLMEngine(quantization="auto", min_free_vram_mb=1800.0)
    eng2 = LocalQwen2VLMEngine(quantization="auto", min_free_vram_mb=1800.0)
    snap = eng1._resolve_local_model_path()
    if snap is not None:
        assert Path(snap).is_dir()
        assert (Path(snap) / "config.json").is_file()
    assert eng1._shared_model is eng2._shared_model


def test_real_cached_qwen_roi_smoke_on_caf_crop():
    # Stage 3G standalone bfloat16 (when EGM is not co-resident) uses P3_A6 on the localized comb crop,
    # while co-resident NF4 uses phase17_nf4_bicubic3x_pad24; both use SHORT_STRICT_PROMPT.
    eng = LocalQwen2VLMEngine(quantization="auto", min_free_vram_mb=1500.0)
    if not eng.is_available():
        pytest.skip("Local CUDA/Qwen2-VL-2B unavailable in this environment.")

    crop = np.full((64, 340, 3), 255, dtype=np.uint8)
    _draw_comb_cells(crop, x1=12, y1=10, num_cells=8, cell_w=36, cell_h=44)
    cv2.putText(crop, "R. RAVI", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 45, 165), 2, cv2.LINE_AA)

    res = eng.transcribe_handwritten_comb_roi(crop, field_hint="customer_name")
    assert res["status"] == "extracted"
    assert "ravi" in res["text"].lower()
    assert res["confidence"] <= CONSERVATIVE_QWEN_ROI_CONFIDENCE
    assert res["latency_ms"] > 0.0
    assert res["peak_vram_mb"] > 0.0
    assert res["quantization"] in ("bfloat16", "bitsandbytes_nf4")
    if res["quantization"] == "bfloat16":
        assert res["preprocessing_profile"] == "stage3g_bf16_denoise_sharp_pad16_lanczos2x"
        assert res["prompt_profile"] == "SHORT_STRICT_PROMPT"
    else:
        assert res["preprocessing_profile"] == "phase17_nf4_bicubic3x_pad24"
        assert res["prompt_profile"] == "SHORT_STRICT_PROMPT"


# ---------------------------------------------------------------------------
# Stage 3A-minimal: Unsupervised ROI localization & PIL preparation tests
# ---------------------------------------------------------------------------


def _draw_comb_cells(img: np.ndarray, x1: int, y1: int, num_cells: int, cell_w: int = 34, cell_h: int = 44) -> None:
    """Draws empty grey comb grid boxes similar to CAF customer-name forms."""
    for idx in range(num_cells):
        cx1 = x1 + idx * cell_w
        cv2.rectangle(img, (cx1, y1), (cx1 + cell_w, y1 + cell_h), (125, 125, 125), 1)


def test_stage3a_roi_excludes_trailing_empty_cells_and_applicant_photo():
    page = np.ones((2400, 1600, 3), dtype=np.uint8) * 255
    _draw_comb_cells(page, x1=250, y1=505, num_cells=27, cell_w=34, cell_h=45)
    # Draw blue pen handwriting strictly inside x=280..720
    for x in range(280, 721, 38):
        cv2.line(page, (x, 514), (x + 20, 542), (140, 40, 20), 3)
        cv2.line(page, (x + 20, 514), (x, 542), (140, 40, 20), 3)
    # Solid dark applicant photo box on the right edge (x=1220..1500)
    cv2.rectangle(page, (1220, 440), (1500, 620), (35, 35, 35), -1)

    kept = [
        SimpleNamespace(text="Customer's Name", confidence=0.90, bbox_processed=(70.0, 512.0, 150.0, 20.0)),
        SimpleNamespace(text="Father's Name", confidence=0.90, bbox_processed=(70.0, 585.0, 150.0, 20.0)),
    ]
    low = [
        SimpleNamespace(text="puv0da1k", confidence=0.35, bbox_processed=(280.0, 510.0, 440.0, 42.0)),
    ]

    roi = locate_unresolved_customer_name_comb_roi(page, kept, low, existing_form_candidates=[])
    assert roi is not None
    bx = roi["roi_bbox"]
    assert bx["x1"] <= 280.0
    assert bx["x2"] >= 720.0
    # Must exclude trailing empty boxes (730..1168) and applicant photo frame (1220..1500)
    assert bx["x2"] < 900.0


def test_stage3a_roi_trims_empty_leading_cells_without_clipping_ink():
    page = np.ones((2400, 1600, 3), dtype=np.uint8) * 255
    _draw_comb_cells(page, x1=250, y1=488, num_cells=26, cell_w=34, cell_h=44)
    # Cells x=250..540 intentionally left empty; dark blue handwriting starts at x=560..1010
    for x in range(560, 1005, 36):
        cv2.line(page, (x, 494), (x + 18, 526), (135, 30, 15), 3)

    kept = [
        SimpleNamespace(text="Customer Name", confidence=0.89, bbox_processed=(65.0, 492.0, 145.0, 20.0)),
        SimpleNamespace(text="Father's Name", confidence=0.89, bbox_processed=(65.0, 565.0, 145.0, 20.0)),
    ]
    low = [
        SimpleNamespace(text="Nagerj0h", confidence=0.34, bbox_processed=(555.0, 490.0, 455.0, 40.0)),
    ]

    roi = locate_unresolved_customer_name_comb_roi(page, kept, low, existing_form_candidates=[])
    assert roi is not None
    bx = roi["roi_bbox"]
    # Leading empty boxes (x=250..535) must be trimmed while all ink (560..1005) stays inside
    assert bx["x1"] >= 510.0
    assert bx["x1"] <= 562.0
    assert bx["x2"] >= 1005.0


def test_stage3a_roi_preserves_ascenders_and_prepare_pil_image_white_border():
    page = np.ones((2400, 1600, 3), dtype=np.uint8) * 255
    _draw_comb_cells(page, x1=280, y1=500, num_cells=16, cell_w=34, cell_h=44)
    # Tall ascender (e.g. 'Y' / 'h') reaching y=491 above comb top y=500
    cv2.line(page, (585, 491), (585, 538), (140, 30, 10), 3)
    cv2.line(page, (600, 504), (820, 534), (140, 30, 10), 3)

    kept = [
        SimpleNamespace(text="Customer Name", confidence=0.90, bbox_processed=(65.0, 505.0, 145.0, 20.0)),
        SimpleNamespace(text="Father's Name", confidence=0.90, bbox_processed=(65.0, 575.0, 145.0, 20.0)),
    ]
    low = [
        SimpleNamespace(text="Terran", confidence=0.33, bbox_processed=(580.0, 502.0, 250.0, 38.0)),
    ]
    roi = locate_unresolved_customer_name_comb_roi(page, kept, low, existing_form_candidates=[])
    assert roi is not None
    assert roi["roi_bbox"]["y1"] <= 491.0

    # Verify _prepare_pil_image(roi_mode=True) adds neutral white border & upscales thin strips without distortion
    eng = LocalQwen2VLMEngine()
    tight_strip = np.zeros((70, 480, 3), dtype=np.uint8)  # dark strip so white padding edges are observable
    pil_roi = eng._prepare_pil_image(tight_strip, roi_mode=True)
    arr_roi = np.array(pil_roi)
    assert pil_roi.height >= 112
    assert tuple(arr_roi[0, 0]) == (255, 255, 255)
    assert tuple(arr_roi[-1, -1]) == (255, 255, 255)
    # Aspect ratio stays proportional to 3x-upscaled padded strip (~(480*3+48)/(70*3+48) = 5.77)
    assert 4.4 <= (pil_roi.width / float(pil_roi.height)) <= 6.2

    # Non-ROI printed/full-page path remains unaltered (no ROI white border, max_dim=1280)
    full_page = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pil_full = eng._prepare_pil_image(full_page, roi_mode=False)
    arr_full = np.array(pil_full)
    assert max(pil_full.size) == 1280
    assert tuple(arr_full[0, 0]) == (0, 0, 0)


def test_stage3a_real_pdf_roi_geometry_1160_1153_1166():
    import fitz
    from extraction.pdf_raster_utils import try_extract_native_1to1_raster
    from ocr.rapid_engine import RapidOCREngine

    caf_dir = Path("airtel client/Synthetic CAF")
    pdfs = {
        "1160": caf_dir / "SYNTH_CAF_DOC.pdf",
        "1153": caf_dir / "SYNTH_CAF_DOC.pdf",
        "1166": caf_dir / "SYNTH_CAF_DOC.pdf",
    }
    if not all(p.is_file() for p in pdfs.values()):
        pytest.skip("CAF PDF fixtures not present.")

    ocr = RapidOCREngine()
    rois = {}
    for key, pdf_path in pdfs.items():
        with fitz.open(str(pdf_path)) as doc:
            native_bgr, _ = try_extract_native_1to1_raster(doc, doc[0])
        assert native_bgr is not None
        ocr_res = ocr.extract_text(native_bgr, page_number=1)
        roi = locate_unresolved_customer_name_comb_roi(
            native_bgr,
            list(ocr_res.lines),
            list(getattr(ocr_res, "low_confidence_lines", [])),
            existing_form_candidates=[],
        )
        assert roi is not None, f"Expected customer-name ROI for {key}"
        rois[key] = roi

    # Tightened unsupervised bounds vs bloated Stage 2B/2C crops (~1250-1325px wide)
    assert rois["1160"]["roi_bbox"]["x1"] >= 270.0
    assert rois["1160"]["roi_bbox"]["x2"] <= 960.0
    assert rois["1160"]["crop_dimensions"]["width"] < 700

    assert rois["1153"]["roi_bbox"]["x2"] <= 400.0
    assert rois["1153"]["crop_dimensions"]["width"] < 280

    assert rois["1166"]["roi_bbox"]["x1"] >= 540.0
    assert rois["1166"]["roi_bbox"]["x2"] <= 1090.0
    assert rois["1166"]["roi_bbox"]["y1"] <= 480.0
    assert rois["1166"]["crop_dimensions"]["width"] < 550


def test_stage3a_provenance_and_page2_proof_independence():
    page = _make_blank_comb_page()
    kept = [
        SimpleNamespace(text="Customer's Name", confidence=0.90, bbox_processed=(70.0, 512.0, 150.0, 20.0)),
        SimpleNamespace(text="Father's Name", confidence=0.90, bbox_processed=(70.0, 585.0, 150.0, 20.0)),
    ]
    low = [
        SimpleNamespace(text="Terrani Nagerjoth", confidence=0.36, bbox_processed=(300.0, 510.0, 450.0, 40.0)),
    ]

    roi = locate_unresolved_customer_name_comb_roi(page, kept, low, existing_form_candidates=[])
    assert roi is not None
    # Proof text on Page 2 must never leak into ROI localization or Qwen output
    assert "RAMESH" not in str(roi)

    mock_vlm = _MockAvailableVLM(text="Kotla Ramesha", conf=0.74)
    runner = QwenCombFallbackRunner(vlm_engine=mock_vlm, max_rois_per_document=1)
    q_res = runner.transcribe_roi(page, roi["roi_bbox"], field_hint="customer_name")
    assert q_res["text"] == "Kotla Ramesha"
    assert q_res["confidence"] <= CONSERVATIVE_QWEN_ROI_CONFIDENCE

    # Arbitrate with Page 2 proof difference -> original OCR preserved and status remains conservative
    name_engine = UniversalCustomerNameEngine()
    bx = roi["roi_bbox"]
    res = name_engine.extract_and_validate(
        page_records=[
            {"page_number": 1, "lines": [], "low_confidence_lines": [], "width": 1600.0, "height": 2400.0},
            {"page_number": 2, "lines": [], "low_confidence_lines": [], "width": 1600.0, "height": 2400.0},
        ],
        doc_type="airtel_caf",
        parser_candidates=[
            {
                "value": line["text"],
                "page_number": 1,
                "bounding_box": {"x1": 300.0, "y1": 510.0, "x2": 750.0, "y2": 550.0},
                "document_source": "form",
                "extraction_method": "ocr_horizontal_neighbor",
                "ocr_confidence": line["confidence"],
                "association_confidence": 0.80,
                "source_role": "labeled_kv",
                "field_label": "Customer's Name",
                "ocr_text": line["text"],
            }
            for line in roi["original_row_ocr"]
        ]
        + [
            {
                "value": q_res["text"],
                "page_number": 1,
                "bounding_box": {"x1": bx["x1"], "y1": bx["y1"], "x2": bx["x2"], "y2": bx["y2"]},
                "document_source": "form",
                "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
                "ocr_confidence": q_res["confidence"],
                "association_confidence": 0.88,
                "source_role": "labeled_kv",
                "field_label": "Customer's Name",
                "ocr_text": q_res["text"],
            },
            {
                "value": "KOTLA RAMESH",
                "page_number": 2,
                "bounding_box": {"x1": 100.0, "y1": 200.0, "x2": 320.0, "y2": 230.0},
                "document_source": "proof",
                "extraction_method": "caf_proof_parser",
                "ocr_confidence": 0.94,
                "association_confidence": 0.90,
                "source_role": "identity_proof",
                "field_label": "Name",
                "ocr_text": "KOTLA RAMESH",
            },
        ],
    )
    assert res.validation_status.value in ("NEEDS_REVIEW", "MISMATCH")
    assert res.validation_status.value != "VERIFIED"
    methods = {c.source.extraction_method for c in res.candidates}
    assert "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct" in methods
    assert "ocr_horizontal_neighbor" in methods
    assert "caf_proof_parser" in methods
    orig_cands = [c for c in res.candidates if c.source.extraction_method == "ocr_horizontal_neighbor"]
    assert orig_cands[0].source.ocr_text == "Terrani Nagerjoth"
    assert orig_cands[0].source.ocr_confidence == pytest.approx(0.36)


def test_stage3g_coresident_nf4_guard_and_phase5_numeric_fidelity():
    from extraction.universal_extractor import _corroborate_stage3d_field_value
    from ocr.vlm_qwen_gpu import _is_egm_coresident

    assert isinstance(_is_egm_coresident(), bool)

    # Phase 5: Guard against silent truncation on 11+ digit phone or 7-digit multi-zero PIN predictions
    assert _corroborate_stage3d_field_value("alt_phone", "89000000004", "9000000004") == (False, None, None)
    assert _corroborate_stage3d_field_value("alt_phone", "09000000004", "9000000004") == (
        True,
        "9000000004",
        "page2_proof_phone_match",
    )
    assert _corroborate_stage3d_field_value("pincode", "5000016", "500016") == (False, None, None)
    assert _corroborate_stage3d_field_value("pincode", "500016", "Andhra Pradesh 500016") == (
        True,
        "500016",
        "page2_proof_pincode_match",
    )

    # Phase 13 Batch 2: Preserve genuine 4-digit Year of Birth only as partial NEEDS_REVIEW evidence (never VERIFIED full DOB)
    assert _corroborate_stage3d_field_value("dob", "1978", "Year of Birth: 1978") == (
        False,
        "1978",
        "page2_proof_yob_partial",
    )


def test_skv_and_name_engine_noise_and_label_guards():
    from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
    from extraction.name_engine import _match_customer_label, _is_non_customer_label, TEMPLATE_NOISE_EXACT

    skv = SpatialKeyValueAssociationEngine()
    assert skv.validate_association_semantics("email", "ID")[0] is False
    assert skv.validate_association_semantics("email", "Permanent")[0] is False
    assert skv.validate_association_semantics("email", "If you area Foreign National")[0] is False
    assert skv.validate_association_semantics("email", "pinaka.k@gmail.com")[0] is True

    assert skv.validate_association_semantics("date_of_birth", "Temporary/2050")[0] is False
    assert skv.validate_association_semantics("date_of_birth", "Age")[0] is False
    assert skv.validate_association_semantics("date_of_birth", "01/07/1958")[0] is True
    assert skv.validate_association_semantics("date_of_birth", "1978")[0] is True

    assert skv.validate_association_semantics("aadhaar_number", "28/10/2011")[0] is False
    assert skv.validate_association_semantics("aadhaar_number", "900000000003")[0] is True

    assert skv.validate_association_semantics("city", "State Q")[0] is False
    assert skv.validate_association_semantics("city", "Hyderabad")[0] is True

    assert _is_non_customer_label("Ope.Name") is True
    assert _is_non_customer_label("CallinoPhrtyNumber") is True
    assert _match_customer_label("Ope.Name") == (None, 0.0)
    assert _match_customer_label("Custontr's Nume.")[0] == "customer_name"
    assert "product" in TEMPLATE_NOISE_EXACT


