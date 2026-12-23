"""
DocuForge AI — Safe 1:1 Native Embedded-Raster PDF Detection & Extraction Utilities
=================================================================================
Stage 1 Remediation:
Detects when a PDF page contains a single upright embedded raster matching the PDF
page geometry at 1:1 point-to-pixel scale without unsafe overlays, and decodes the
native raster cleanly in BGR uint8 without an upscale->downscale round-trip.
All vector, mixed-content, non-1:1, masked, CMYK, rotated, or EXIF-transformed
pages fall back cleanly to PyMuPDF `page.get_pixmap(dpi=...)`.
"""

import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image


_SIG_RECT_TOLERANCE_PT = 2.5
_BBOX_TOLERANCE_PT = 1.0
_MIN_NATIVE_DIM_PX = 100


def _rect_inside_any(inner: fitz.Rect, containers: List[fitz.Rect], tol: float = _SIG_RECT_TOLERANCE_PT) -> bool:
    for c in containers:
        expanded = fitz.Rect(c.x0 - tol, c.y0 - tol, c.x1 + tol, c.y1 + tol)
        if expanded.contains(inner):
            return True
    return False


def _is_safe_colorspace(cs_num: int, cs_name: str) -> bool:
    if cs_num not in (1, 3):
        return False
    if not cs_name:
        return True
    if cs_name in ("DeviceRGB", "DeviceGray"):
        return True
    return cs_name.startswith("ICCBased(RGB") or cs_name.startswith("ICCBased(Gray")


def try_extract_native_1to1_raster(
    doc: fitz.Document,
    page: fitz.Page,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Inspect `page` and extract its native raster in OpenCV BGR uint8 iff:
      - page rotation == 0 and page rect has positive width/height
      - page contains exactly 1 image reference and 1 placement with smask == 0
      - page has no annotations, no vector drawings, no non-signature widgets,
        and no vector text outside Signature widgets
      - embedded image placement & transform match page rect at 1:1 scale (upright, unskewed)
      - embedded colorspace is 8-bit Gray/RGB (no CMYK/palette/alpha) and EXIF orientation == 1
      - decoded raster pixel dimensions match embedded metadata and page rect (<= 1 px tolerance)

    Returns:
        (bgr_image_or_None, diagnostic_metadata)
    """
    meta: Dict[str, Any] = {"eligible": False, "reason": "uninspected", "native_max_dim_px": 0}

    rot = int(getattr(page, "rotation", 0) or 0) % 360
    if rot != 0:
        meta["reason"] = f"nonzero_page_rotation_{rot}"
        return None, meta

    rect = page.rect
    p_width = float(rect.width)
    p_height = float(rect.height)
    if p_width <= 0.0 or p_height <= 0.0:
        meta["reason"] = "invalid_page_rect"
        return None, meta

    imgs = page.get_images(full=True)
    if len(imgs) != 1:
        meta["reason"] = f"image_count_{len(imgs)}_not_1"
        return None, meta

    xref = int(imgs[0][0] or 0)
    smask_ref = int(imgs[0][1] or 0)
    if xref <= 0 or smask_ref != 0:
        meta["reason"] = "invalid_xref_or_smask"
        return None, meta

    img_infos = page.get_image_info(xrefs=True)
    if len(img_infos) != 1:
        meta["reason"] = f"image_placement_count_{len(img_infos)}_not_1"
        return None, meta

    info = img_infos[0]
    info_xref = int(info.get("xref", 0) or 0)
    if info_xref and info_xref != xref:
        meta["reason"] = "xref_mismatch"
        return None, meta

    meta_w = int(info.get("width", 0) or 0)
    meta_h = int(info.get("height", 0) or 0)
    meta["native_max_dim_px"] = max(meta_w, meta_h)
    if meta_w < _MIN_NATIVE_DIM_PX or meta_h < _MIN_NATIVE_DIM_PX:
        meta["reason"] = "raster_below_min_dimensions"
        return None, meta

    # Check 1:1 dimension match against PDF page rect
    if abs(float(meta_w) - p_width) > _BBOX_TOLERANCE_PT or abs(float(meta_h) - p_height) > _BBOX_TOLERANCE_PT:
        meta["reason"] = f"non_1to1_dimensions_{meta_w}x{meta_h}_vs_{p_width:.1f}x{p_height:.1f}"
        return None, meta

    # Verify placement bbox covers full page rect without offset/crop
    bbox = info.get("bbox")
    if not bbox or len(bbox) != 4:
        meta["reason"] = "missing_image_bbox"
        return None, meta
    bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if (
        abs(bx0 - float(rect.x0)) > _BBOX_TOLERANCE_PT
        or abs(by0 - float(rect.y0)) > _BBOX_TOLERANCE_PT
        or abs(bx1 - float(rect.x1)) > _BBOX_TOLERANCE_PT
        or abs(by1 - float(rect.y1)) > _BBOX_TOLERANCE_PT
    ):
        meta["reason"] = "image_bbox_not_full_page"
        return None, meta

    # Verify affine transform is upright, unskewed, unflipped 1:1 full-page mapping
    transform = info.get("transform")
    if not transform or len(transform) != 6:
        meta["reason"] = "missing_image_transform"
        return None, meta
    ta, tb, tc, td, te, tf = (float(v) for v in transform)
    if (
        ta <= 0.0
        or td <= 0.0
        or abs(tb) > 1e-3
        or abs(tc) > 1e-3
        or abs(ta - p_width) > _BBOX_TOLERANCE_PT
        or abs(td - p_height) > _BBOX_TOLERANCE_PT
        or abs(te - float(rect.x0)) > _BBOX_TOLERANCE_PT
        or abs(tf - float(rect.y0)) > _BBOX_TOLERANCE_PT
    ):
        meta["reason"] = "unsafe_or_transformed_image_matrix"
        return None, meta

    # Reject annotations, vector drawings, non-signature widgets, or vector text outside signature stamps
    if list(page.annots() or []):
        meta["reason"] = "has_annotations"
        return None, meta

    sig_widget_rects: List[fitz.Rect] = []
    for widget in page.widgets() or []:
        if getattr(widget, "field_type", None) != fitz.PDF_WIDGET_TYPE_SIGNATURE:
            meta["reason"] = "has_non_signature_widget"
            return None, meta
        sig_widget_rects.append(fitz.Rect(widget.rect))

    if page.get_drawings():
        meta["reason"] = "has_vector_drawings"
        return None, meta

    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        has_nonempty = any(
            str(span.get("text", "")).strip()
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        )
        if not has_nonempty:
            continue
        blk_rect = fitz.Rect(block.get("bbox", (0, 0, 0, 0)))
        if not sig_widget_rects or not _rect_inside_any(blk_rect, sig_widget_rects):
            meta["reason"] = "has_non_signature_vector_text"
            return None, meta

    # Extract embedded stream bytes safely
    try:
        base_img = doc.extract_image(xref)
    except Exception as exc:
        meta["reason"] = f"extract_image_failed:{type(exc).__name__}"
        return None, meta

    if not isinstance(base_img, dict) or not base_img.get("image"):
        meta["reason"] = "empty_extracted_image"
        return None, meta

    if int(base_img.get("smask", 0) or 0) != 0:
        meta["reason"] = "extracted_image_has_smask"
        return None, meta

    ext_w = int(base_img.get("width", 0) or 0)
    ext_h = int(base_img.get("height", 0) or 0)
    meta["native_max_dim_px"] = max(meta["native_max_dim_px"], ext_w, ext_h)
    if ext_w != meta_w or ext_h != meta_h:
        meta["reason"] = "extracted_dims_mismatch_placement"
        return None, meta

    bpc = int(base_img.get("bpc", 8) or 8)
    if bpc != 8:
        meta["reason"] = f"unsupported_bpc_{bpc}"
        return None, meta

    cs_num = int(base_img.get("colorspace", 0) or 0)
    cs_name = str(info.get("cs-name") or base_img.get("cs-name") or "").strip()
    if not _is_safe_colorspace(cs_num, cs_name):
        meta["reason"] = f"unsafe_colorspace_{cs_num}_{cs_name}"
        return None, meta

    # Decode via PIL to validate EXIF orientation, true channel mode, and integrity
    try:
        with Image.open(io.BytesIO(base_img["image"])) as pil_img:
            exif_orient = pil_img.getexif().get(0x0112)
            if exif_orient not in (None, 1):
                meta["reason"] = f"unsafe_exif_orientation_{exif_orient}"
                return None, meta

            if pil_img.mode not in ("RGB", "L"):
                meta["reason"] = f"unsafe_pil_mode_{pil_img.mode}"
                return None, meta

            pil_img.load()
            if pil_img.size != (ext_w, ext_h):
                meta["reason"] = "decoded_size_mismatch"
                return None, meta

            arr = np.asarray(pil_img, dtype=np.uint8)
            if pil_img.mode == "RGB":
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    except Exception as exc:
        meta["reason"] = f"pil_decode_failed:{type(exc).__name__}"
        return None, meta

    if bgr.ndim != 3 or bgr.shape[:2] != (ext_h, ext_w) or bgr.shape[2] != 3:
        meta["reason"] = "decoded_shape_invalid"
        return None, meta

    meta.update({
        "eligible": True,
        "reason": "verified_1to1_native_raster",
        "width": ext_w,
        "height": ext_h,
        "ext": base_img.get("ext"),
        "colorspace_name": cs_name or ("DeviceRGB" if cs_num == 3 else "DeviceGray"),
        "signature_widget_count": len(sig_widget_rects),
    })
    return bgr, meta
