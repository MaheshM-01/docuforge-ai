"""
DocuForge AI — Stage 1 Native 1:1 Embedded-Raster Rendering Tests
=================================================================
Verifies:
1. Accurate 1:1 embedded raster detection (exact dims, BGR color fidelity, signature widget allowance).
2. Zero 200 DPI upscale -> downscale round-trip when page is verified 1:1 native raster (both OCR and ROI receive exact native image).
3. Safe fallback to PyMuPDF `get_pixmap` for:
   - pure vector PDFs
   - mixed-content PDFs (1:1 raster + non-signature vector text or vector drawings)
   - non-1:1 raster pages (higher-res or lower-res embedded rasters)
   - multi-image pages
   - rotated PDF pages (`rotation != 0`)
   - embedded JPEGs with non-default EXIF orientation (`Orientation != 1`)
   - CMYK / RGBA-smask / unsafe colorspaces
   - pages with annotations
"""

import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf as fitz
import pytest
from PIL import Image

from extraction.pdf_raster_utils import try_extract_native_1to1_raster
from extraction.universal_extractor import UniversalDocumentExtractor
from ocr.models import (
    EngineStatus,
    ExtractionMethod,
    OCRPageResult,
    OCRProcessingMetadata,
    OrientationResolutionResult,
)


def _dummy_ocr_result(page_number: int = 1, text: str = "Invoice No: INV-1001") -> OCRPageResult:
    return OCRPageResult(
        page_number=page_number,
        raw_text=text,
        lines=[],
        low_confidence_lines=[],
        mean_confidence=0.92,
        orientation=OrientationResolutionResult(resolved_angle=0, confidence=0.99),
        metadata=OCRProcessingMetadata(
            engine_name="RapidOCR",
            extraction_method=ExtractionMethod.RAPIDOCR,
            engine_status=EngineStatus.REAL_OCR,
            latency_ms=1.0,
        ),
    )


def _make_rgb_pattern_image(width: int = 400, height: int = 600) -> np.ndarray:
    """Create a BGR image with distinct colored quadrants to verify RGB<->BGR correctness."""
    bgr = np.full((height, width, 3), 255, dtype=np.uint8)
    # Top-left: pure Blue in BGR = (255, 0, 0)
    bgr[20:100, 20:100] = (255, 0, 0)
    # Top-right: pure Red in BGR = (0, 0, 255)
    bgr[20:100, width - 100 : width - 20] = (0, 0, 255)
    # Bottom-left: pure Green in BGR = (0, 255, 0)
    bgr[height - 100 : height - 20, 20:100] = (0, 255, 0)
    cv2.putText(bgr, "CUSTOMER NAME: TEST", (40, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return bgr


def _make_1to1_raster_pdf(
    width: int = 400,
    height: int = 600,
    fmt: str = ".png",
    exif_orientation: int | None = None,
) -> tuple[bytes, np.ndarray]:
    bgr = _make_rgb_pattern_image(width, height)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    if fmt.lower() in (".jpg", ".jpeg"):
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[0x0112] = exif_orientation
            pil_img.save(buf, format="JPEG", quality=98, exif=exif)
        else:
            pil_img.save(buf, format="JPEG", quality=98)
    else:
        pil_img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=float(width), height=float(height))
    page.insert_image(fitz.Rect(0, 0, float(width), float(height)), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes, bgr


def test_detect_and_reuse_native_1to1_raster_color_and_pixels():
    """Verified 1:1 RGB PNG/JPEG raster must decode with exact dimensions and BGR channel order."""
    pdf_bytes, expected_bgr = _make_1to1_raster_pdf(width=400, height=600, fmt=".png")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        bgr, meta = try_extract_native_1to1_raster(doc, doc[0])
    finally:
        doc.close()

    assert meta["eligible"] is True
    assert meta["reason"] == "verified_1to1_native_raster"
    assert bgr is not None
    assert bgr.shape == (600, 400, 3)
    assert np.array_equal(bgr, expected_bgr)
    # Explicitly verify BGR channels (top-left blue patch = [255, 0, 0], top-right red patch = [0, 0, 255])
    assert tuple(int(v) for v in bgr[50, 50]) == (255, 0, 0)
    assert tuple(int(v) for v in bgr[50, 350]) == (0, 0, 255)
    assert tuple(int(v) for v in bgr[550, 50]) == (0, 255, 0)


def test_native_1to1_pipeline_skips_get_pixmap_and_preserves_ocr_and_roi_dims(monkeypatch):
    """For verified 1:1 pages, pipeline reuses native raster for OCR and ROI without calling get_pixmap."""
    pdf_bytes, expected_bgr = _make_1to1_raster_pdf(width=1200, height=1800, fmt=".png")
    extractor = UniversalDocumentExtractor()

    captured_ocr_imgs = []
    captured_roi_imgs = []
    pixmap_calls = []

    orig_get_pixmap = fitz.Page.get_pixmap

    def _spy_pixmap(self, *args, **kwargs):
        pixmap_calls.append(self.number)
        return orig_get_pixmap(self, *args, **kwargs)

    def _spy_ocr(img, page_number=1, language="en"):
        captured_ocr_imgs.append(img.copy())
        return _dummy_ocr_result(page_number=page_number, text="Customer Name: TEST")

    def _spy_egm(page_images, filename="", doc_id=""):
        for _, p_img, _ in page_images:
            captured_roi_imgs.append(p_img.copy())
        return None

    monkeypatch.setattr(fitz.Page, "get_pixmap", _spy_pixmap)
    monkeypatch.setattr(extractor.ocr_engine, "extract_text", _spy_ocr)
    monkeypatch.setattr(
        extractor.htr_engine,
        "analyze_page_handwriting",
        lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}},
    )
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", _spy_egm)

    res = extractor.process(file_bytes=pdf_bytes, filename="native_1to1.pdf")

    assert pixmap_calls == [], f"Expected zero get_pixmap calls on verified 1:1 raster, saw {pixmap_calls}"
    assert len(captured_ocr_imgs) == 1
    assert len(captured_roi_imgs) == 1
    assert captured_ocr_imgs[0].shape == (1800, 1200, 3)
    assert captured_roi_imgs[0].shape == (1800, 1200, 3)
    assert np.array_equal(captured_ocr_imgs[0], expected_bgr)
    assert np.array_equal(captured_roi_imgs[0], expected_bgr)

    p0_telem = res["raw_ocr_telemetry"]["pages"][0]
    assert p0_telem["render_mode"] == "native_1to1_raster"
    assert p0_telem["native_raster_reused"] is True
    assert p0_telem["native_raster_fallback_reason"] is None
    assert p0_telem["render_dpi"] == 72
    assert p0_telem["ocr_scale"] == 1.0
    assert p0_telem["rendered_dimensions_px"] == {"width": 1200, "height": 1800}
    assert p0_telem["ocr_input_dimensions_px"] == {"width": 1200, "height": 1800}


def test_fallback_for_vector_pdf_and_mixed_content_and_drawings(monkeypatch):
    """Pure vector PDFs, mixed-content (raster+vector text), and vector drawings must fall back to get_pixmap."""
    extractor = UniversalDocumentExtractor()
    monkeypatch.setattr(extractor.ocr_engine, "extract_text", lambda img, page_number=1, language="en": _dummy_ocr_result(page_number))
    monkeypatch.setattr(
        extractor.htr_engine,
        "analyze_page_handwriting",
        lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}},
    )
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    # 1) Pure vector PDF
    doc_vec = fitz.open()
    pg_vec = doc_vec.new_page(width=595, height=842)
    pg_vec.insert_text((50, 80), "TAX INVOICE #12345\nTotal: Rs. 500.00", fontsize=12)
    vec_bytes = doc_vec.tobytes()
    doc_vec.close()

    res_vec = extractor.process(vec_bytes, filename="vector_only.pdf")
    t_vec = res_vec["raw_ocr_telemetry"]["pages"][0]
    assert t_vec["native_raster_reused"] is False
    assert t_vec["render_mode"] == "pixmap_render"
    assert t_vec["native_raster_fallback_reason"] == "image_count_0_not_1"
    assert t_vec["render_dpi"] == 200
    assert t_vec["rendered_dimensions_px"] == {"width": int(round(595 * 200 / 72)), "height": int(round(842 * 200 / 72))}

    # 2) Mixed content: 1:1 embedded raster + vector text overlay (no signature widget)
    raster_bytes, _ = _make_1to1_raster_pdf(width=500, height=700, fmt=".png")
    doc_mix = fitz.open(stream=raster_bytes, filetype="pdf")
    doc_mix[0].insert_text((50, 120), "Dynamic Vector Overlay Header", fontsize=14)
    mix_bytes = doc_mix.tobytes()
    doc_mix.close()

    res_mix = extractor.process(mix_bytes, filename="mixed_content.pdf")
    t_mix = res_mix["raw_ocr_telemetry"]["pages"][0]
    assert t_mix["native_raster_reused"] is False
    assert t_mix["render_mode"] == "pixmap_render"
    assert t_mix["native_raster_fallback_reason"] == "has_non_signature_vector_text"
    assert t_mix["render_dpi"] == 200

    # 3) Vector drawings on top of 1:1 raster
    doc_draw = fitz.open(stream=raster_bytes, filetype="pdf")
    doc_draw[0].draw_rect(fitz.Rect(20, 20, 200, 100), color=(0, 0, 0), width=1.5)
    draw_bytes = doc_draw.tobytes()
    doc_draw.close()

    res_draw = extractor.process(draw_bytes, filename="raster_with_drawings.pdf")
    t_draw = res_draw["raw_ocr_telemetry"]["pages"][0]
    assert t_draw["native_raster_reused"] is False
    assert t_draw["native_raster_fallback_reason"] == "has_vector_drawings"


def test_fallback_for_non_1to1_multi_image_rotated_exif_cmyk_and_annotations():
    """Verify every unsafe or non-1:1 condition rejects native reuse and preserves fallback."""
    # A. Non-1:1 scaled raster (e.g. 800x1200 raster placed into 400x600 PDF page)
    big_bgr = _make_rgb_pattern_image(800, 1200)
    ok, enc = cv2.imencode(".png", big_bgr)
    assert ok
    doc_scaled = fitz.open()
    p_scaled = doc_scaled.new_page(width=400.0, height=600.0)
    p_scaled.insert_image(fitz.Rect(0, 0, 400.0, 600.0), stream=enc.tobytes())
    _, meta_scaled = try_extract_native_1to1_raster(doc_scaled, doc_scaled[0])
    doc_scaled.close()
    assert meta_scaled["eligible"] is False
    assert meta_scaled["reason"].startswith("non_1to1_dimensions_")

    # B. Multi-image page (2 images)
    sm_bgr = _make_rgb_pattern_image(200, 200)
    ok2, enc2 = cv2.imencode(".png", sm_bgr)
    assert ok2
    doc_multi = fitz.open()
    p_multi = doc_multi.new_page(width=400.0, height=600.0)
    p_multi.insert_image(fitz.Rect(0, 0, 200.0, 200.0), stream=enc2.tobytes())
    p_multi.insert_image(fitz.Rect(0, 250, 200.0, 450.0), stream=enc2.tobytes())
    _, meta_multi = try_extract_native_1to1_raster(doc_multi, doc_multi[0])
    doc_multi.close()
    assert meta_multi["eligible"] is False
    assert meta_multi["reason"] == "image_count_2_not_1"

    # C. Rotated page (90 deg)
    base_bytes, _ = _make_1to1_raster_pdf(width=400, height=600, fmt=".png")
    doc_rot = fitz.open(stream=base_bytes, filetype="pdf")
    doc_rot[0].set_rotation(90)
    _, meta_rot = try_extract_native_1to1_raster(doc_rot, doc_rot[0])
    doc_rot.close()
    assert meta_rot["eligible"] is False
    assert meta_rot["reason"] == "nonzero_page_rotation_90"

    # D. EXIF Orientation != 1 embedded JPEG
    exif_bytes, _ = _make_1to1_raster_pdf(width=400, height=600, fmt=".jpg", exif_orientation=6)
    doc_exif = fitz.open(stream=exif_bytes, filetype="pdf")
    _, meta_exif = try_extract_native_1to1_raster(doc_exif, doc_exif[0])
    doc_exif.close()
    assert meta_exif["eligible"] is False
    assert meta_exif["reason"] == "unsafe_exif_orientation_6"

    # E. CMYK JPEG embedded at 1:1
    cmyk_pil = Image.new("CMYK", (400, 600), color=(0, 200, 200, 0))
    cmyk_buf = io.BytesIO()
    cmyk_pil.save(cmyk_buf, format="JPEG")
    doc_cmyk = fitz.open()
    p_cmyk = doc_cmyk.new_page(width=400.0, height=600.0)
    p_cmyk.insert_image(fitz.Rect(0, 0, 400.0, 600.0), stream=cmyk_buf.getvalue())
    _, meta_cmyk = try_extract_native_1to1_raster(doc_cmyk, doc_cmyk[0])
    doc_cmyk.close()
    assert meta_cmyk["eligible"] is False
    assert "colorspace" in meta_cmyk["reason"]

    # F. Page annotation
    doc_ann = fitz.open(stream=base_bytes, filetype="pdf")
    doc_ann[0].add_text_annot((50, 50), "Review note")
    _, meta_ann = try_extract_native_1to1_raster(doc_ann, doc_ann[0])
    doc_ann.close()
    assert meta_ann["eligible"] is False
    assert meta_ann["reason"] == "has_annotations"


@pytest.mark.parametrize(
    "pdf_rel,expected_shapes",
    [
        ("tests/fixtures/synthetic_caf_05.pdf", [(2606, 1656, 3), (2433, 1656, 3)]),
        ("tests/fixtures/synthetic_caf_06.pdf", [(2462, 1568, 3), (2436, 1658, 3)]),
        ("tests/fixtures/synthetic_caf_07.pdf", [(2410, 1658, 3), (1401, 1652, 3)]),
    ],
)
def test_real_caf_pdfs_detected_as_1to1_native_rasters(pdf_rel, expected_shapes):
    """Verify all pages of the three forensic CAF PDFs qualify cleanly at 1:1 native scale."""
    pdf_path = Path(pdf_rel)
    if not pdf_path.exists():
        pytest.skip(f"CAF PDF not available: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    try:
        assert len(doc) == len(expected_shapes)
        for idx, exp_shape in enumerate(expected_shapes):
            bgr, meta = try_extract_native_1to1_raster(doc, doc[idx])
            assert meta["eligible"] is True, f"{pdf_path.name} P{idx+1} rejected: {meta['reason']}"
            assert bgr is not None and bgr.shape == exp_shape
    finally:
        doc.close()
