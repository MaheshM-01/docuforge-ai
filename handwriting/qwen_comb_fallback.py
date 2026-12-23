"""
DocuForge AI — Localized Qwen2-VL-2B Handwriting Comb-Box ROI Fallback (Stage 2B)
================================================================================
Invokes locally cached Qwen2-VL-2B-Instruct ONLY for localized handwritten ROI crops
that remain unresolved or low-confidence after primary RapidOCR / CombCharacterRecognizer.
Never sends entire pages, never mutates or overwrites original OCR evidence, never uses
proof/ground-truth text for correction, and degrades cleanly when Qwen is unavailable.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from configs.logging_config import logger
from handwriting.models import HandwrittenFieldResult


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_SUBLABEL_RE = re.compile(
    r"(?:f[il]rst\s*name|middle\s*name|last\s*n[au]r?me|surname|as\s*given|poi\s*attached)",
    re.IGNORECASE,
)
_CUST_NAME_LINE_RE = re.compile(
    r"(?:[cd]ustomer(?:'?s)?\s*name|custontr(?:'?s)?\s*name|subscriber(?:'?s)?\s*name|applicant(?:'?s)?\s*name)",
    re.IGNORECASE,
)
_GENERIC_NAME_ANCHOR_RE = re.compile(r"^name\s*(?:[/\\:*]|$)", re.IGNORECASE)
_ECHO_PREFIX_RE = re.compile(
    r"^(?:customer(?:'?s)?\s*name|applicant(?:'?s)?\s*name|subscriber(?:'?s)?\s*name|name)\s*[:：\-]\s*",
    re.IGNORECASE,
)

# Never treat VLM ROI fallback output as auto-verified OCR (>= 0.78); keep conservative so
# ambiguous readings remain NEEDS_REVIEW under UniversalCustomerNameEngine.
CONSERVATIVE_QWEN_ROI_CONFIDENCE = 0.74


def is_comb_field_unresolved(field_result: HandwrittenFieldResult) -> Tuple[bool, str]:
    """Determines whether a segmented comb-box field requires localized VLM fallback."""
    txt = (field_result.recognized_text or "").strip()
    conf = float(field_result.confidence or 0.0)
    if not field_result.is_legible:
        return True, "illegible_comb_field"
    if "?" in txt:
        return True, "partial_illegible_comb_chars"
    if _CJK_CHAR_RE.search(txt):
        return True, "non_latin_mojibake_comb_output"
    if conf < 0.70:
        return True, "low_comb_ocr_confidence"
    return False, "resolved"


def crop_has_real_handwriting_ink(crop_bgr: np.ndarray) -> bool:
    """Checks for non-border interior ink so blank grid lines do not trigger VLM inference."""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return False
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 16:
        return False
    pad_y = max(2, int(round(h * 0.14)))
    pad_x = max(2, int(round(w * 0.04)))
    if h - 2 * pad_y < 4 or w - 2 * pad_x < 8:
        inner = crop_bgr
    else:
        inner = crop_bgr[pad_y : h - pad_y, pad_x : w - pad_x]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if len(inner.shape) == 3 else inner
    dark_px = int(np.count_nonzero(gray < 170))
    ratio = float(dark_px) / float(max(1, inner.shape[0] * inner.shape[1]))
    return dark_px >= 35 and ratio >= 0.008


def _extract_xyxy(line_obj: Any) -> Optional[Tuple[float, float, float, float]]:
    bx = getattr(line_obj, "bbox", None)
    if bx is None:
        bx = getattr(line_obj, "bbox_processed", None)
    if bx is None:
        return None
    if hasattr(bx, "x1") and hasattr(bx, "y1") and hasattr(bx, "x2") and hasattr(bx, "y2"):
        return float(bx.x1), float(bx.y1), float(bx.x2), float(bx.y2)
    if isinstance(bx, (list, tuple)) and len(bx) == 4:
        return float(bx[0]), float(bx[1]), float(bx[0] + bx[2]), float(bx[1] + bx[3])
    if isinstance(bx, dict):
        if all(k in bx for k in ("x1", "y1", "x2", "y2")):
            return float(bx["x1"]), float(bx["y1"]), float(bx["x2"]), float(bx["y2"])
        if all(k in bx for k in ("x", "y", "w", "h")):
            return float(bx["x"]), float(bx["y"]), float(bx["x"] + bx["w"]), float(bx["y"] + bx["h"])
    return None


def _is_resolved_form_candidate(cand: Dict[str, Any]) -> bool:
    """Checks whether an existing Page 1 / form name candidate is already cleanly resolved."""
    if cand.get("document_source") not in (None, "form", "single_document"):
        return False
    if int(cand.get("page_number") or 1) != 1:
        return False
    conf = float(cand.get("ocr_confidence") or 0.0)
    if conf < 0.78:
        return False
    val = str(cand.get("value") or "").strip()
    if not val:
        return False
    try:
        from extraction.name_engine import _is_non_customer_label, preserve_and_clean_name
        cleaned, _ = preserve_and_clean_name(val)
        if not cleaned or _is_non_customer_label(cleaned) or _is_non_customer_label(str(cand.get("field_label") or "")):
            return False
    except Exception:
        pass
    if re.search(r"(.)\1{3,}", val.replace(" ", "")):
        return False
    return True


def _find_first_dob_comb_border_x(
    page_img_bgr: np.ndarray,
    lx1: float,
    ly1: float,
    lx2: float,
    ly2: float,
) -> Optional[int]:
    """
    Detects the first comb-box vertical divider inside a merged inline DOB anchor
    (e.g. '6. Date of Birth: 01 01') using vertical stroke continuity and left whitespace.
    Returns safe x1 just left of the border, or None if no reliable border is found.
    """
    if page_img_bgr is None or page_img_bgr.size == 0:
        return None
    img_h, img_w = page_img_bgr.shape[:2]
    y1 = max(0, int(round(ly1)) - 2)
    y2 = min(img_h, int(round(ly2)) + 4)
    band_h = y2 - y1
    if band_h < 10:
        return None

    scan_start = max(0, int(round(lx1 + (lx2 - lx1) * 0.25)))
    scan_end = min(img_w, int(round(lx2 - 3)))
    if scan_end - scan_start < 12:
        return None

    gray = cv2.cvtColor(page_img_bgr[y1:y2, max(0, scan_start - 6):scan_end], cv2.COLOR_BGR2GRAY)
    offset_x = max(0, scan_start - 6)
    dark_col = (gray < 155).sum(axis=0)
    min_line_px = max(8, int(round(band_h * 0.45)))
    max_ws_px = max(2, int(round(band_h * 0.20)))

    for gx in range(scan_start, scan_end):
        idx = gx - offset_x
        if dark_col[idx] >= min_line_px:
            left_slice = dark_col[max(0, idx - 6):max(0, idx - 1)]
            if left_slice.size >= 3 and int(left_slice.max()) <= max_ws_px:
                return max(0, gx - 4)
    return None


def _find_dob_age_split_x(
    page_img_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Optional[int]:
    """
    Detects a clear inter-comb whitespace gap separating a DOB comb (>=140px wide)
    from an adjacent Age comb when RapidOCR missed the 'Age:' label.
    Returns safe right boundary x2, or None if separation is ambiguous.
    """
    if page_img_bgr is None or page_img_bgr.size == 0 or (x2 - x1) < 180:
        return None
    img_h, img_w = page_img_bgr.shape[:2]
    ry1 = max(0, y1)
    ry2 = min(img_h, y2)
    rx1 = max(0, x1)
    rx2 = min(img_w, x2)
    band_h = ry2 - ry1
    if band_h < 10 or (rx2 - rx1) < 180:
        return None

    gray = cv2.cvtColor(page_img_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    dark_col = (gray < 155).sum(axis=0)
    min_line_px = max(8, int(round(band_h * 0.45)))
    raw_xs = [rx1 + int(i) for i in range(len(dark_col)) if dark_col[i] >= min_line_px]
    if len(raw_xs) < 4:
        return None

    # Merge adjacent pixels belonging to the same vertical divider line
    borders: List[int] = [raw_xs[0]]
    for x in raw_xs[1:]:
        if x - borders[-1] <= 4:
            borders[-1] = x
        else:
            borders.append(x)

    if len(borders) < 4:
        return None

    dob_steps = [
        borders[i + 1] - borders[i]
        for i in range(len(borders) - 1)
        if 12 <= (borders[i + 1] - borders[i]) <= 42 and (borders[i + 1] - rx1) <= 230
    ]
    if not dob_steps:
        return None
    dob_steps.sort()
    median_cell = float(dob_steps[len(dob_steps) // 2])
    min_inter_gap = max(36.0, median_cell * 1.45)

    for i in range(len(borders) - 1):
        b_cur = borders[i]
        b_nxt = borders[i + 1]
        if (b_cur - rx1) >= 140 and (b_nxt - b_cur) >= min_inter_gap:
            return min(rx2, b_cur + 6)
    return None


def _refine_comb_roi_bounds(
    page_img_bgr: np.ndarray,
    start_x: int,
    max_x: int,
    y1: int,
    y2: int,
    anchor_y1: float,
    anchor_y2: float,
    row_hit_boxes: Sequence[Tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    sublabel_y1: Optional[float] = None,
) -> Tuple[int, int, int, int]:
    """
    Refines a candidate comb-row crop using strictly unsupervised ink geometry:
    1. Detects and stops before any dense right-side applicant photo frame (never clipping row_hits).
    2. Computes horizontal stroke span inside the comb-cell core band (ignoring grid lines & sub-labels).
    3. Expands upward slightly if non-red ascenders touch the top crop edge.
    """
    band_h = max(1, y2 - y1)
    max_hit_x2 = max((bx[2] for bx in row_hit_boxes), default=0.0)
    right_limit = int(max(start_x + 80, min(img_w - 16, max_x)))

    # 1. Detect right-side applicant photo block (high dense non-white fill past 68% width & past row_hits)
    pad_in = max(2, int(round(band_h * 0.16)))
    iy1 = min(y2 - 2, y1 + pad_in)
    iy2 = max(iy1 + 2, y2 - pad_in)
    photo_scan_start = max(start_x + 220, int(round(img_w * 0.68)), int(round(max_hit_x2 + 12.0)))
    if photo_scan_start < right_limit - 40:
        sub_band = page_img_bgr[iy1:iy2, photo_scan_start:right_limit]
        if sub_band.size > 0:
            gray_sub = cv2.cvtColor(sub_band, cv2.COLOR_BGR2GRAY)
            # Empty/handwritten comb cells are >70% bright paper per column; photos/collars fill vertically
            col_dark_frac = (gray_sub < 185).mean(axis=0)
            win = min(50, len(col_dark_frac))
            if win >= 25:
                kernel = np.ones(win, dtype=np.float32) / float(win)
                smooth_fill = np.convolve(col_dark_frac.astype(np.float32), kernel, mode="valid")
                dense_hits = np.where(smooth_fill >= 0.42)[0]
                if len(dense_hits) > 0:
                    photo_edge_x = photo_scan_start + int(dense_hits[0]) - 8
                    if photo_edge_x >= max(start_x + 140, int(round(max_hit_x2 + 8.0))):
                        right_limit = min(right_limit, photo_edge_x)

    # 2. Compute unsupervised interior stroke mask on the comb-cell core band
    # Vertical core aligned to anchor/comb row so sub-labels below & banners above do not trigger ink hits
    core_y1 = max(y1 + 3, int(round(min(anchor_y1, y1 + band_h * 0.22))))
    core_y2 = min(y2 - max(6, int(round(band_h * 0.18))), int(round(max(anchor_y2 + 10.0, y1 + band_h * 0.70))))
    if sublabel_y1 is not None and int(round(sublabel_y1)) - 5 > core_y1 + 8:
        core_y2 = min(core_y2, int(round(sublabel_y1)) - 5)
    if core_y2 - core_y1 < 12:
        core_y1 = y1 + max(2, int(round(band_h * 0.15)))
        core_y2 = max(core_y1 + 6, y2 - max(2, int(round(band_h * 0.20))))
        if sublabel_y1 is not None and int(round(sublabel_y1)) - 4 > core_y1 + 6:
            core_y2 = min(core_y2, int(round(sublabel_y1)) - 4)

    strip = page_img_bgr[core_y1:core_y2, start_x:right_limit]
    if strip.size == 0 or strip.shape[1] < 20 or strip.shape[0] < 6:
        return start_x, y1, right_limit, y2

    core_h = strip.shape[0]
    b_ch, g_ch, r_ch = cv2.split(strip)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    # Pen ink: blue/dark-blue ink (exclude red banners where R >> B) or crisp dark strokes
    non_red_pen = (b_ch.astype(np.int16) - r_ch.astype(np.int16) >= 16) & (gray < 210)
    dark_ink = (gray < 140) & (r_ch.astype(np.int16) - b_ch.astype(np.int16) < 35)
    raw_ink = np.where(non_red_pen | dark_ink, 255, 0).astype(np.uint8)
    blue_mask_u8 = np.where(non_red_pen, 255, 0).astype(np.uint8)

    # Suppress neutral vertical comb dividers & horizontal rules (including 1px JPEG anti-aliasing)
    # on the localization mask only, while protecting colored pen ink strokes.
    dark_u8 = np.where(dark_ink, 255, 0).astype(np.uint8)
    v_k_len = max(8, int(round(core_h * 0.60)))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k_len))
    v_lines = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, v_kernel)
    v_lines = cv2.dilate(v_lines, np.ones((1, 3), dtype=np.uint8))
    h_k_len = max(20, int(round(core_h * 0.90)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_k_len, 1))
    h_lines = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, h_kernel)
    h_lines = cv2.dilate(h_lines, np.ones((3, 1), dtype=np.uint8))
    grid_mask = cv2.bitwise_or(v_lines, h_lines)
    neutral_grid = cv2.bitwise_and(grid_mask, cv2.bitwise_not(blue_mask_u8))
    clean_ink = cv2.bitwise_and(raw_ink, cv2.bitwise_not(neutral_grid))

    col_counts = (clean_ink > 0).sum(axis=0)
    raw_active_cols = np.where(col_counts >= 3)[0]
    if len(raw_active_cols) > 0:
        active_set = set(int(c) for c in raw_active_cols)
        filtered_active = np.array(
            [
                c for c in raw_active_cols
                if sum(1 for dc in range(-4, 5) if (int(c) + dc) in active_set) >= 2
            ],
            dtype=raw_active_cols.dtype,
        )
        active_cols = filtered_active if len(filtered_active) > 0 else raw_active_cols
    else:
        active_cols = raw_active_cols

    rx1, rx2 = start_x, right_limit
    if len(active_cols) > 0:
        # Cluster active columns with word/letter spacing tolerance (<= 95 px)
        clusters: List[Tuple[int, int]] = []
        c_start = int(active_cols[0])
        c_prev = c_start
        for cx in active_cols[1:]:
            cx_i = int(cx)
            if cx_i - c_prev > 95:
                clusters.append((c_start, c_prev))
                c_start = cx_i
            c_prev = cx_i
        clusters.append((c_start, c_prev))

        # Keep clusters with genuine stroke mass anchored near row_hits (never isolated divider specks)
        meaningful = [
            (a, b) for (a, b) in clusters
            if int(col_counts[a : b + 1].sum()) >= 25
        ]
        chosen_clusters: List[Tuple[int, int]] = []
        if row_hit_boxes and meaningful:
            for cl_a, cl_b in meaningful:
                abs_a, abs_b = start_x + cl_a, start_x + cl_b
                overlaps_hit = any(
                    min(abs_b + 35, bx[2] + 45) >= max(abs_a - 35, bx[0] - 45)
                    for bx in row_hit_boxes
                )
                # Preserve genuine ink clusters lying left of partial RapidOCR hits (e.g. '2-86' before 'Hehma' or 'KOTLA' before 'Mermra')
                cl_sum = int(col_counts[cl_a : cl_b + 1].sum())
                cl_density = float(cl_sum) / float(max(1, cl_b - cl_a + 1))
                left_of_hit = abs_b <= int(max_hit_x2 + 20.0) and cl_sum >= 30 and cl_density >= 0.7
                if overlaps_hit or left_of_hit:
                    chosen_clusters.append((cl_a, cl_b))
            # Include any neighbor cluster separated by <= 160 px when it has real ink mass
            # (captures missing trailing digits/characters while still excluding trailing empty comb cells).
            if chosen_clusters:
                ca0 = min(a for a, _ in chosen_clusters)
                cb0 = max(b for _, b in chosen_clusters)
                for cl_a, cl_b in meaningful:
                    if (cl_a, cl_b) not in chosen_clusters:
                        cl_sum = int(col_counts[cl_a : cl_b + 1].sum())
                        cl_density = float(cl_sum) / float(max(1, cl_b - cl_a + 1))
                        if (cl_a <= cb0 + 160 and cl_b >= ca0 - 160) and cl_sum >= 35 and cl_density >= 0.75:
                            chosen_clusters.append((cl_a, cl_b))
        if not chosen_clusters:
            chosen_clusters = meaningful or [max(clusters, key=lambda ab: int(col_counts[ab[0] : ab[1] + 1].sum()))]

        ink_left = min(a for a, _ in chosen_clusters)
        ink_right = max(b for _, b in chosen_clusters)
        if row_hit_boxes:
            min_hit_x1 = int(min(bx[0] for bx in row_hit_boxes))
            max_hit_x2_i = int(max(bx[2] for bx in row_hit_boxes))
            abs_left = min(start_x + ink_left, min_hit_x1)
            abs_right = max(start_x + ink_right, max_hit_x2_i)
        else:
            abs_left = start_x + ink_left
            abs_right = start_x + ink_right

        x_pad = max(16, int(round(band_h * 0.30)))
        rx1 = max(start_x, abs_left - x_pad)
        rx2 = min(right_limit, abs_right + x_pad)
        if (rx2 - rx1) < 160:
            expand = (160 - (rx2 - rx1)) // 2 + 12
            rx1 = max(start_x, rx1 - expand)
            rx2 = min(right_limit, rx2 + expand)

    # 3. Top-ascender safety: allow at most +6px upward for ascenders touching top edge (never red banners/upper row)
    min_safe_y1 = max(0, y1 - 6)
    for _step in range(2):
        if y1 <= min_safe_y1 or y1 <= 4:
            break
        top_strip = page_img_bgr[y1 : min(y2, y1 + 3), rx1:rx2]
        if top_strip.size == 0:
            break
        tb, _, tr = cv2.split(top_strip)
        ts_gray = cv2.cvtColor(top_strip, cv2.COLOR_BGR2GRAY)
        non_red_top = ((tb.astype(np.int16) - tr.astype(np.int16) >= 16) & (ts_gray < 210)) | (
            (ts_gray < 115) & (tr.astype(np.int16) - tb.astype(np.int16) < 35)
        )
        stroke_px = int(np.count_nonzero(non_red_top))
        fill_ratio = float(stroke_px) / float(max(1, top_strip.shape[0] * top_strip.shape[1]))
        if 0 < stroke_px <= int(0.20 * top_strip.shape[1] * top_strip.shape[0]) and fill_ratio >= 0.005:
            y1 = max(min_safe_y1, y1 - 3)
        else:
            break

    # 4. Trim printed column sub-labels below the active comb writing row (e.g., First/Middle/Last Name)
    # ONLY when no blue/dark handwriting strokes descend across the sub-label boundary band.
    if sublabel_y1 is not None:
        sub_y = int(round(float(sublabel_y1)))
        min_safe_bottom = max(int(round(anchor_y2)) + 2, y1 + 18)
        hit_bottom = max((int(round(bx[3])) for bx in row_hit_boxes if bx[1] < sub_y - 4), default=0)
        target_y2 = min(y2, sub_y + 1)
        if hit_bottom <= sub_y + 2 and target_y2 >= min_safe_bottom and sub_y <= y2 + 4:
            # Start 2px below sub_y so the bottom horizontal comb border line does not count as a descender.
            guard_strip = page_img_bgr[max(y1, sub_y + 2) : min(img_h, y2, sub_y + 6), rx1:rx2]
            descender_crossing = False
            if guard_strip.size > 0:
                gb, _, gr = cv2.split(guard_strip)
                gg = cv2.cvtColor(guard_strip, cv2.COLOR_BGR2GRAY)
                blue_desc = int(np.count_nonzero((gb.astype(np.int16) - gr.astype(np.int16) >= 25) & (gg < 190)))
                # Orange/red printed sub-labels have R > B; dark black/blue pen descenders have B >= R
                dark_non_orange = int(np.count_nonzero((gg < 120) & (gr.astype(np.int16) - gb.astype(np.int16) < 25)))
                if blue_desc >= 18 or dark_non_orange >= max(20, int(0.03 * guard_strip.shape[0] * guard_strip.shape[1])):
                    descender_crossing = True
            if not descender_crossing:
                y2 = target_y2

    return int(rx1), int(y1), int(rx2), int(y2)


def locate_unresolved_customer_name_comb_roi(
    page_img_bgr: np.ndarray,
    page_lines: Sequence[Any],
    low_conf_lines: Sequence[Any],
    existing_form_candidates: Sequence[Dict[str, Any]] = (),
    spatial_associations: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Dynamically locates an unresolved Page 1 customer-name comb-box ROI directly from
    anchor label & neighbor geometry. Returns None if Form customer name is already
    resolved (>= 0.78) or if no valid anchor / bounded ROI can be constructed.
    """
    if page_img_bgr is None or not isinstance(page_img_bgr, np.ndarray) or page_img_bgr.size == 0:
        return None
    img_h, img_w = page_img_bgr.shape[:2]
    if img_h < 120 or img_w < 200:
        return None

    # Gate 1: Do not invoke Qwen if Page 1 customer name is already resolved cleanly
    for cand in existing_form_candidates:
        if _is_resolved_form_candidate(cand):
            return None

    if isinstance(spatial_associations, dict):
        for sk in ("customer_name", "applicant_name", "subscriber_name", "full_name"):
            assoc = spatial_associations.get(sk)
            if not isinstance(assoc, dict):
                continue
            if int(assoc.get("page_number") or 1) != 1:
                continue
            if assoc.get("evidence", {}).get("source") == "generic_inline_discovery":
                continue
            s_val = str(assoc.get("value_text") or "").strip()
            s_conf = float(assoc.get("confidence") or 0.0)
            s_lbl = str(assoc.get("label_text") or "")
            if s_val and s_conf >= 0.78:
                try:
                    from extraction.name_engine import _is_non_customer_label, preserve_and_clean_name
                    cleaned, _ = preserve_and_clean_name(s_val)
                    if cleaned and not _is_non_customer_label(cleaned) and not _is_non_customer_label(s_lbl):
                        return None
                except Exception:
                    return None

    # Gate 2: Locate explicit customer-name anchor label on Page 1 (top-to-bottom so upper customer block wins)
    try:
        from extraction.name_engine import _is_non_customer_label
    except Exception:
        def _is_non_customer_label(_t: str) -> bool:
            return False

    img_h_p1 = page_img_bgr.shape[0]
    _SECTION_HEADER_RE = re.compile(
        r"\b(?:personal\s+details|subscriber\s+details|applicant\s+details|customer\s+details|section\s*\d+)\b",
        re.IGNORECASE,
    )
    _NON_CUST_NEIGHBOR_RE = re.compile(
        r"\b(?:local\s+refer(?:ence|ee)|calling\s+party|distributor|retailer|dealer|declarant|witness|nominee|referee|pos\s+name)\b",
        re.IGNORECASE,
    )

    sorted_p1_lines = sorted(
        [(ln, _extract_xyxy(ln)) for ln in page_lines],
        key=lambda item: (item[1][1] if item[1] is not None else 1e9, item[1][0] if item[1] is not None else 1e9),
    )

    anchor_line = None
    anchor_bbox = None
    for line, bx in sorted_p1_lines:
        txt = (getattr(line, "text", str(line)) or "").strip()
        if not txt or _is_non_customer_label(txt) or _SUBLABEL_RE.search(txt) or _SECTION_HEADER_RE.search(txt):
            continue
        cleaned_lbl = re.sub(r"[^A-Za-z'/\s:*]", "", txt).strip()
        is_explicit_cust = bool(_CUST_NAME_LINE_RE.search(cleaned_lbl))
        is_generic_name = bool(_GENERIC_NAME_ANCHOR_RE.match(cleaned_lbl))
        if is_explicit_cust or is_generic_name:
            if bx is not None and (bx[2] - bx[0]) >= 20.0:
                if is_generic_name and not is_explicit_cust:
                    # Generic 'Name' in lower half of page or near Local Reference / Distributor / Calling Party is never Customer Name
                    if bx[1] > img_h_p1 * 0.55:
                        continue
                    near_non_cust = any(
                        nbx is not None
                        and abs(nbx[1] - bx[1]) <= 120.0
                        and _NON_CUST_NEIGHBOR_RE.search((getattr(nln, "text", "") or ""))
                        for nln, nbx in sorted_p1_lines
                    )
                    if near_non_cust:
                        continue
                anchor_line = line
                anchor_bbox = bx
                break

    if anchor_line is None or anchor_bbox is None:
        return None

    lx1, ly1, lx2, ly2 = anchor_bbox
    anchor_text = (getattr(anchor_line, "text", str(anchor_line)) or "").strip()
    lh = max(12.0, ly2 - ly1)

    # Check inline high-confidence value inside anchor line itself ("Full Name: John Doe")
    m_inline = re.search(r"[:：]\s*(.+)$", anchor_text)
    if m_inline and float(getattr(anchor_line, "confidence", 0.0) or 0.0) >= 0.78:
        inline_v = m_inline.group(1).strip()
        if len(inline_v) >= 2:
            try:
                from extraction.name_engine import preserve_and_clean_name
                if preserve_and_clean_name(inline_v)[0]:
                    return None
            except Exception:
                return None

    # Gather same-row OCR lines/fragments to the right of the anchor label (strict horizontal band overlap
    # so adjacent rows above like Title / Type of connection / Personal Details are never pulled into row_hits).
    all_lines = list(page_lines) + list(low_conf_lines)
    row_hits: List[Tuple[Any, Tuple[float, float, float, float]]] = []
    l_cy = 0.5 * (ly1 + ly2)
    for line in all_lines:
        if line is anchor_line:
            continue
        bx = _extract_xyxy(line)
        if bx is None:
            continue
        vx1, vy1, vx2, vy2 = bx
        v_cy = 0.5 * (vy1 + vy2)
        v_overlap = min(ly2, vy2) - max(ly1, vy1)
        l_txt_row = (getattr(line, "text", "") or "").strip()
        if _SECTION_HEADER_RE.search(l_txt_row):
            continue
        if vx1 >= lx2 - 10.0 and (v_overlap > 2.0 or abs(v_cy - l_cy) <= max(14.0, lh * 0.65)):
            row_hits.append((line, bx))

    # Do not trigger Qwen if a clean high-conf non-label name line is already on that exact row
    for line, _ in row_hits:
        l_txt = (getattr(line, "text", "") or "").strip()
        l_conf = float(getattr(line, "confidence", 0.0) or 0.0)
        if l_conf >= 0.78 and len(l_txt) >= 3 and not _SUBLABEL_RE.search(l_txt) and not _is_non_customer_label(l_txt):
            try:
                from extraction.name_engine import preserve_and_clean_name
                if preserve_and_clean_name(l_txt)[0]:
                    return None
            except Exception:
                pass

    # Upper & lower printed field boundaries prevent bleeding into Title/SIM above or Father's Name below
    upper_bound = max(0.0, ly1 - max(10.0, lh * 0.65))
    for line in page_lines:
        if line is anchor_line or float(getattr(line, "confidence", 0.0) or 0.0) < 0.55:
            continue
        bx = _extract_xyxy(line)
        if bx is None:
            continue
        _, _, ox2, oy2 = bx
        o_txt = (getattr(line, "text", "") or "").strip()
        is_above_hdr = _SECTION_HEADER_RE.search(o_txt) and bx[1] < ly1 and oy2 <= ly2
        if ox2 > lx2 + 20.0 and (oy2 <= ly1 + 2.0 or is_above_hdr) and oy2 > upper_bound:
            upper_bound = oy2 + 2.0

    lower_bound = min(float(img_h), ly2 + max(48.0, lh * 2.5))
    for line in page_lines:
        if line is anchor_line or float(getattr(line, "confidence", 0.0) or 0.0) < 0.65:
            continue
        bx = _extract_xyxy(line)
        if bx is None:
            continue
        _, oy1, _, _ = bx
        l_txt = getattr(line, "text", "") or ""
        if oy1 > ly2 + 6.0 and oy1 < lower_bound and not _SUBLABEL_RE.search(l_txt):
            lower_bound = oy1 - 6.0

    non_sublabel_hits = [
        (ln, b) for ln, b in row_hits
        if not _SUBLABEL_RE.search((getattr(ln, "text", "") or "").strip())
    ]
    active_hits = non_sublabel_hits or row_hits
    if active_hits:
        vy1_min = min(b[1] for _, b in active_hits)
        vy2_max = max(b[3] for _, b in active_hits)
        y1 = int(max(upper_bound, min(ly1 - 8.0, vy1_min - 8.0)))
        y2 = int(min(lower_bound, max(ly2 + lh * 1.2, vy2_max + 8.0)))
    else:
        y1 = int(upper_bound)
        y2 = int(lower_bound)

    search_x1 = int(max(0.0, lx2 + 6.0))
    max_x = int(min(img_w - 20, max(search_x1 + 200, img_w * 0.93)))
    x1 = max(0, search_x1)
    y1 = max(0, y1)
    x2 = min(img_w, max_x)
    y2 = min(img_h, y2)

    sublabel_ys = [
        bx[1] for ln in page_lines
        for bx in (_extract_xyxy(ln),)
        if bx is not None
        and bx[0] >= max(0.0, lx2 - 10.0)
        and bx[1] > ly1 + 6.0
        and bx[1] <= y2 + 12.0
        and _SUBLABEL_RE.search((getattr(ln, "text", "") or "").strip())
    ]
    sublabel_y1 = min(sublabel_ys) if sublabel_ys else None

    if (x2 - x1) >= 20 and (y2 - y1) >= 8:
        x1, y1, x2, y2 = _refine_comb_roi_bounds(
            page_img_bgr=page_img_bgr,
            start_x=x1,
            max_x=x2,
            y1=y1,
            y2=y2,
            anchor_y1=ly1,
            anchor_y2=ly2,
            row_hit_boxes=[b for _, b in active_hits],
            img_w=img_w,
            img_h=img_h,
            sublabel_y1=sublabel_y1,
        )

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_h < 16 or crop_w < 60:
        return None
    # Strictly prohibit whole-page or oversized crops
    if crop_h > int(img_h * 0.18) or (crop_w * crop_h) > int(img_w * img_h * 0.20):
        return None

    # Summarize original low-confidence OCR evidence near the anchor for side-by-side audit
    orig_candidates = [
        {
            "text": (getattr(ln, "text", "") or "").strip(),
            "confidence": round(float(getattr(ln, "confidence", 0.0) or 0.0), 4),
            "bbox": {"x1": bx[0], "y1": bx[1], "x2": bx[2], "y2": bx[3]},
        }
        for ln, bx in row_hits
        if (getattr(ln, "text", "") or "").strip() and not _SUBLABEL_RE.search(getattr(ln, "text", "") or "")
    ]

    return {
        "anchor_text": anchor_text,
        "anchor_bbox": {"x1": round(lx1, 1), "y1": round(ly1, 1), "x2": round(lx2, 1), "y2": round(ly2, 1)},
        "roi_bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
        "crop_dimensions": {"width": int(crop_w), "height": int(crop_h)},
        "original_row_ocr": orig_candidates,
        "trigger_reason": "unresolved_or_low_conf_form_name_comb",
    }


_FIELD_ANCHOR_SPECS: List[Tuple[str, re.Pattern]] = [
    (
        "father_name",
        re.compile(
            r"(?:father(?:'?s)?(?:/mother(?:'?s)?)?(?:/husband(?:'?s)?)?\s*name|husband(?:'?s)?\s*name)",
            re.IGNORECASE,
        ),
    ),
    (
        "dob",
        re.compile(r"(?:date\s*of\s*birth|\bd\.?\s*[o0]\.?\s*[b8]\.?\b)", re.IGNORECASE),
    ),
    (
        "house_no",
        re.compile(r"(?:house\s*(?:or\s*)?flat\s*no|h\.?\s*no\.?\b)", re.IGNORECASE),
    ),
    (
        "pincode",
        re.compile(r"(?:^p[i1!l]n(?:\s*code)?\b|\bp[i1!l]n\s*code\b)", re.IGNORECASE),
    ),
    (
        "aadhaar",
        re.compile(r"(?:uid\s*aadhaa?r|aadhaa?r\s*(?:no|number))", re.IGNORECASE),
    ),
    (
        "alt_phone",
        re.compile(
            r"(?:a[l1i]t(?:e|er|er?n)?[mn]?ate\s*/?\s*(?:contact|land[l1i]*ne|tel|mobile|no)|"
            r"land[l1i]*ne\s*tel(?:ephone)?\s*(?:no|number|:|$))",
            re.IGNORECASE,
        ),
    ),
    (
        "state",
        re.compile(r"(?:^|\b)(?:st[aei]t[eu]|stat[eu])\*?\s*(?:/\s*u[rt]\b|[:：/])", re.IGNORECASE),
    ),
    (
        "sim_iccid",
        re.compile(r"(?:\bsim\s*(?:no\.?|number|iccid)\b|\biccid\b|\bserial\s*no\.?\b)", re.IGNORECASE),
    ),
    (
        "mobile_number",
        re.compile(r"\bmob[il1][l1][aeo]?\s*(?:no\.?|number)?\b", re.IGNORECASE),
    ),
    (
        "voter_id",
        re.compile(r"(?:pan\s*na?o?\s*/?\s*photo\s*id\s*no|photo\s*id\s*no|voter\s*id\s*(?:no|number))", re.IGNORECASE),
    ),
]

_GENERIC_RIGHT_LABEL_RE = re.compile(
    r"(?:street|village|city|town|district|state|pin(?:\s*code|\b)|date\s*of\s*birth|age\b|as\s*on\b|ason\b|"
    r"nationality|gender|e-?mail|pan|alternate|alt(?:er)?nate|uid\s*not\s*available|"
    r"locality|tehsil|photo\s*id|house\s*or\s*flat|\bfax\b|occupation|0ccupation|"
    r"to\s*be\s*f[il]+ed|ret[a-z]*ler|\bimsi\b|signature)",
    re.IGNORECASE,
)


def _locate_anchor_field_roi(
    page_img_bgr: np.ndarray,
    page_lines: Sequence[Any],
    low_conf_lines: Sequence[Any],
    field_name: str,
    anchor_pattern: re.Pattern,
) -> Optional[Dict[str, Any]]:
    """
    Stage 3D: Anchor-based localized ROI builder for unresolved handwritten Page 1 fields.
    Only operates where a printed label anchor exists on the page; stops before right-hand
    sibling printed labels and skips empty/blank regions.
    """
    img_h, img_w = page_img_bgr.shape[:2]
    indexed_lines: List[Tuple[Any, Tuple[float, float, float, float], str]] = []
    for line in page_lines:
        txt = (getattr(line, "text", str(line)) or "").strip()
        if not txt or _SUBLABEL_RE.search(txt):
            continue
        bx = _extract_xyxy(line)
        if bx is None or (bx[2] - bx[0]) < 12.0:
            continue
        indexed_lines.append((line, bx, txt))

    # Top-to-bottom anchor ordering so Local/Applicant details come first
    indexed_lines.sort(key=lambda item: (item[1][1], item[1][0]))

    candidate_anchors: List[Tuple[Any, Tuple[float, float, float, float], str]] = []
    for idx, (line, bx, txt) in enumerate(indexed_lines):
        cleaned_lbl = re.sub(r"[^A-Za-z'/\s:.-]", "", txt).strip()
        if not (anchor_pattern.search(txt) or anchor_pattern.search(cleaned_lbl)):
            continue
        # Exclude UID declaration checkbox "UID not available" from aadhaar anchor
        if field_name == "aadhaar" and "not avail" in txt.lower():
            continue
        # Exclude POA document checklist lines from alt_phone / voter_id checkbox headers
        if field_name == "alt_phone" and re.search(r"electricity|water\s*bill|last\s*3\s*months|assessment", txt, re.IGNORECASE):
            continue
        if field_name == "voter_id" and re.search(r"credit\s*card|electricity\s*bill|passport|driving\s*licence", txt, re.IGNORECASE):
            continue
        if field_name == "sim_iccid" and re.search(r"declaration|activating|issuing\s+the\s+sim|to\s+be\s+filled|existing|operator|details", txt, re.IGNORECASE):
            continue
        if field_name == "sim_iccid" and "serial" in txt.lower() and not re.search(r"\b(?:sim|iccid)\b", txt, re.IGNORECASE):
            page_ctx_txt = " ".join((t for _, _, t in indexed_lines))
            has_sim_ctx = bool(re.search(r"\b(?:tata|docomo|8991|sim\s*card|imsi)\b", page_ctx_txt, re.IGNORECASE))
            if not has_sim_ctx:
                continue
        if field_name == "mobile_number" and re.search(r"alternate|alt\.|existing|operator|details|connections|held|port|to\s+be\s+filled", txt, re.IGNORECASE):
            continue
        if field_name == "state" and re.search(r"statement|estate|status|signature|stamp|service\s*area|declare|stated\s+above", txt, re.IGNORECASE):
            continue
        # Merge split multi-line anchors (e.g., "Father's/Mother's/" above "Husband's Name")
        ax1, ay1, ax2, ay2 = bx
        merged_txt = txt
        if idx + 1 < len(indexed_lines):
            n_line, n_bx, n_txt = indexed_lines[idx + 1]
            if (
                0.0 <= (n_bx[1] - ay2) <= max(14.0, (ay2 - ay1) * 1.1)
                and abs(n_bx[0] - ax1) <= 80.0
                and anchor_pattern.search(n_txt)
            ):
                ax1 = min(ax1, n_bx[0])
                ay1 = min(ay1, n_bx[1])
                ax2 = max(ax2, n_bx[2])
                ay2 = max(ay2, n_bx[3])
                merged_txt = f"{txt} {n_txt}"
        candidate_anchors.append((line, (ax1, ay1, ax2, ay2), merged_txt))

    if field_name == "alt_phone" and len(candidate_anchors) > 1:
        # Prefer an Alternate/Landline anchor whose row actually has 6+ digits (e.g. filled Permanent row
        # over a blank Present row that happens to sit near a short margin number).
        candidate_anchors.sort(
            key=lambda item: (0 if re.search(r"\d{6,}", item[2]) else 1, item[1][1])
        )

    all_lines = list(page_lines) + list(low_conf_lines)
    for anchor_line, (lx1, ly1, lx2, ly2), anchor_text in candidate_anchors:
        lh = max(12.0, min(40.0, ly2 - ly1))
        l_cy = 0.5 * (ly1 + ly2)

        row_hits: List[Tuple[Any, Tuple[float, float, float, float]]] = []
        for line in all_lines:
            if line is anchor_line:
                continue
            bx = _extract_xyxy(line)
            if bx is None:
                continue
            vx1, vy1, vx2, vy2 = bx
            v_cy = 0.5 * (vy1 + vy2)
            v_overlap = min(ly2, vy2) - max(ly1, vy1)
            if vx1 >= lx2 - 10.0 and (v_overlap > 2.0 or abs(v_cy - l_cy) <= max(14.0, lh * 0.65)):
                row_hits.append((line, bx))

        # Horizontal right-stop boundary: do not cross into adjacent same-row printed labels
        max_x = int(min(img_w - 16, max(int(lx2 + 180), int(img_w * 0.93))))
        for line, (vx1, vy1, vx2, vy2) in row_hits:
            l_txt = (getattr(line, "text", "") or "").strip()
            l_conf = float(getattr(line, "confidence", 0.0) or 0.0)
            v_cy = 0.5 * (vy1 + vy2)
            # Ignore labels from adjacent rows whose vertical center is far from the anchor row
            # (e.g., an ascending handwritten stroke merged into the next row's "Nationality" label).
            if abs(v_cy - l_cy) > max(14.0, lh * 0.65):
                continue
            if field_name == "sim_iccid" and re.match(r"^imsi\b", l_txt, re.IGNORECASE):
                continue
            if vx1 > lx2 + 40.0 and l_conf >= 0.55 and _GENERIC_RIGHT_LABEL_RE.search(l_txt):
                max_x = min(max_x, int(vx1 - 4))
        if field_name == "sim_iccid":
            # Stop before retailer-instruction labels slightly above/overlapping the SIM comb row (never truncate at IMSI)
            for line in all_lines:
                if line is anchor_line:
                    continue
                bx = _extract_xyxy(line)
                if bx is None:
                    continue
                vx1, vy1, vx2, vy2 = bx
                l_txt = (getattr(line, "text", "") or "").strip()
                l_conf = float(getattr(line, "confidence", 0.0) or 0.0)
                if re.match(r"^imsi\b", l_txt, re.IGNORECASE):
                    continue
                if (
                    vx1 > lx2 + 40.0
                    and vy1 <= ly2 + 10.0
                    and vy2 >= ly1 - 14.0
                    and l_conf >= 0.55
                    and _GENERIC_RIGHT_LABEL_RE.search(l_txt)
                ):
                    max_x = min(max_x, int(vx1 - 4))

        # Keep row_hits strictly inside [lx2 - 10, max_x]
        bounded_hits = [
            (ln, bx) for ln, bx in row_hits
            if bx[0] < max_x and not _SUBLABEL_RE.search((getattr(ln, "text", "") or "").strip())
            and not _GENERIC_RIGHT_LABEL_RE.search((getattr(ln, "text", "") or "").strip())
        ]

        upper_bound = max(0.0, ly1 - max(14.0, lh * 0.8))
        for line in page_lines:
            if line is anchor_line or float(getattr(line, "confidence", 0.0) or 0.0) < 0.55:
                continue
            bx = _extract_xyxy(line)
            if bx is None:
                continue
            ox1, _, ox2, oy2 = bx
            if ox2 > lx2 + 20.0 and ox1 < max_x and oy2 <= ly1 + 2.0 and oy2 > upper_bound:
                upper_bound = oy2 + 2.0

        lower_bound = min(float(img_h), ly2 + max(36.0, lh * 2.0))
        for line in page_lines:
            if line is anchor_line or float(getattr(line, "confidence", 0.0) or 0.0) < 0.65:
                continue
            bx = _extract_xyxy(line)
            if bx is None:
                continue
            ox1, oy1, _, _ = bx
            l_txt = getattr(line, "text", "") or ""
            if oy1 > ly2 + 4.0 and oy1 < lower_bound and ox1 < max_x and not _SUBLABEL_RE.search(l_txt):
                lower_bound = oy1 - 4.0

        if bounded_hits:
            vy1_min = min(b[1] for _, b in bounded_hits)
            vy2_max = max(b[3] for _, b in bounded_hits)
            y1 = int(max(max(0.0, upper_bound - 4.0), min(ly1 - 8.0, vy1_min - 8.0)))
            safe_bottom = max(lower_bound, min(float(img_h), vy2_max + 4.0))
            y2 = int(min(safe_bottom, max(ly2 + lh * 1.1, vy2_max + 6.0)))
        else:
            y1 = int(max(0.0, upper_bound - 4.0))
            y2 = int(lower_bound)

        x_gap = 1.0 if field_name in ("pincode", "dob", "sim_iccid", "mobile_number") else 4.0
        search_x1 = int(max(0.0, lx2 + x_gap))
        if field_name == "alt_phone" and (lx2 - lx1) > 250.0:
            m_alt_inline = re.search(r"\d{5,}\s*$", anchor_text)
            if m_alt_inline:
                ratio = min(0.52, m_alt_inline.start() / float(max(1, len(anchor_text))))
                est_val_x1 = lx1 + (lx2 - lx1) * ratio - 24.0
                search_x1 = int(max(lx1 + 80.0, min(search_x1, est_val_x1)))
                max_x = max(max_x, int(min(img_w - 4, lx2 + 12.0)))
        if field_name == "dob":
            # 1. Image-based vertical comb-border detection for merged inline DOB anchors
            #    (fallback to character-length ratio only if no reliable border is detected).
            border_x1 = _find_first_dob_comb_border_x(page_img_bgr, lx1, ly1, lx2, ly2)
            if border_x1 is not None:
                search_x1 = min(search_x1, border_x1)
            else:
                m_dob_inline = re.match(
                    r"^(.*?(?:date\s*of\s*birth|\bd\.?\s*o\.?\s*b\.?)\s*[:：\-]*)\s+(\S.*)$",
                    anchor_text.strip(),
                    re.IGNORECASE,
                )
                if m_dob_inline and len(anchor_text.strip()) > 0:
                    lbl_prefix = m_dob_inline.group(1)
                    ratio = min(0.95, max(0.35, float(len(lbl_prefix)) / float(len(anchor_text.strip()))))
                    est_prefix_end = lx1 + (lx2 - lx1) * ratio
                    search_x1 = min(search_x1, int(max(lx1 + 20.0, est_prefix_end - 6.0)))
            if bounded_hits:
                min_hit_x1 = min(b[0] for _, b in bounded_hits)
                if min_hit_x1 < search_x1 and min_hit_x1 >= lx1 + (lx2 - lx1) * 0.50:
                    search_x1 = int(max(0.0, min_hit_x1 - 6.0))
        x1 = max(0, search_x1)
        y1 = max(0, y1)
        x2 = min(img_w, max_x)
        y2 = min(img_h, y2)

        if field_name == "dob" and (x2 - x1) >= 180 and (y2 - y1) >= 10:
            split_x2 = _find_dob_age_split_x(page_img_bgr, x1, y1, x2, y2)
            if split_x2 is not None and (split_x2 - x1) >= 120:
                x2 = split_x2

        if (x2 - x1) < 32 or (y2 - y1) < 10:
            continue

        x1, y1, x2, y2 = _refine_comb_roi_bounds(
            page_img_bgr=page_img_bgr,
            start_x=x1,
            max_x=x2,
            y1=y1,
            y2=y2,
            anchor_y1=ly1,
            anchor_y2=ly2,
            row_hit_boxes=[b for _, b in bounded_hits],
            img_w=img_w,
            img_h=img_h,
        )

        crop_w = x2 - x1
        crop_h = y2 - y1
        if crop_h < 14 or crop_w < 32:
            continue
        if crop_h > int(img_h * 0.16) or (crop_w * crop_h) > int(img_w * img_h * 0.18):
            continue
        if not crop_has_real_handwriting_ink(page_img_bgr[y1:y2, x1:x2]):
            continue

        orig_candidates = [
            {
                "text": (getattr(ln, "text", "") or "").strip(),
                "confidence": round(float(getattr(ln, "confidence", 0.0) or 0.0), 4),
                "bbox": {"x1": bx[0], "y1": bx[1], "x2": bx[2], "y2": bx[3]},
            }
            for ln, bx in bounded_hits
            if (getattr(ln, "text", "") or "").strip()
        ]
        return {
            "field_name": field_name,
            "anchor_text": anchor_text,
            "anchor_bbox": {"x1": round(lx1, 1), "y1": round(ly1, 1), "x2": round(lx2, 1), "y2": round(ly2, 1)},
            "roi_bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "crop_dimensions": {"width": int(crop_w), "height": int(crop_h)},
            "original_row_ocr": orig_candidates,
            "trigger_reason": f"unresolved_page1_{field_name}_roi",
        }
    return None


def locate_unresolved_field_comb_rois(
    page_img_bgr: np.ndarray,
    page_lines: Sequence[Any],
    low_conf_lines: Sequence[Any],
    unresolved_fields: Optional[Sequence[str]] = None,
    existing_form_candidates: Sequence[Dict[str, Any]] = (),
    spatial_associations: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Stage 3D: Returns prioritized anchor-localized ROIs for unresolved Page 1 fields
    (customer_name, father_name, dob, house_no, pincode, aadhaar, alt_phone, voter_id).
    Never guesses blind coordinates when no printed anchor exists.
    """
    if page_img_bgr is None or not isinstance(page_img_bgr, np.ndarray) or page_img_bgr.size == 0:
        return []
    img_h, img_w = page_img_bgr.shape[:2]
    if img_h < 120 or img_w < 200:
        return []

    target_set = set(unresolved_fields) if unresolved_fields is not None else {
        "customer_name", "father_name", "dob", "house_no", "pincode", "aadhaar", "alt_phone", "state", "voter_id", "sim_iccid", "mobile_number"
    }
    rois: List[Dict[str, Any]] = []

    if "customer_name" in target_set:
        cust_roi = locate_unresolved_customer_name_comb_roi(
            page_img_bgr=page_img_bgr,
            page_lines=page_lines,
            low_conf_lines=low_conf_lines,
            existing_form_candidates=existing_form_candidates,
            spatial_associations=spatial_associations,
        )
        if cust_roi is not None:
            rois.append({"field_name": "customer_name", **cust_roi})

    for f_name, anchor_re in _FIELD_ANCHOR_SPECS:
        if f_name not in target_set:
            continue
        roi = _locate_anchor_field_roi(
            page_img_bgr=page_img_bgr,
            page_lines=page_lines,
            low_conf_lines=low_conf_lines,
            field_name=f_name,
            anchor_pattern=anchor_re,
        )
        if roi is not None:
            rois.append(roi)

    return rois


def locate_page2_gender_roi(
    page_img_bgr: np.ndarray,
    page_lines: Sequence[Any],
    low_conf_lines: Sequence[Any],
) -> Optional[Dict[str, Any]]:
    """
    Stage 3D: Locates a tight printed Sex / Gender value crop on a Page 2 proof document
    (e.g. Voter ID 'Sex : F' where RapidOCR dropped 'F' at < 0.50 confidence).
    """
    if page_img_bgr is None or not isinstance(page_img_bgr, np.ndarray) or page_img_bgr.size == 0:
        return None
    img_h, img_w = page_img_bgr.shape[:2]
    all_lines = list(page_lines) + list(low_conf_lines)

    for line in page_lines:
        txt = (getattr(line, "text", str(line)) or "").strip()
        if not re.search(r"(?:\bsex\b|\bgender\b)", txt, re.IGNORECASE):
            continue
        # Skip if clean gender is already present inline at normal confidence
        if float(getattr(line, "confidence", 0.0) or 0.0) >= 0.78 and re.search(
            r":\s*(?:Male|Female|[MF])\b", txt, re.IGNORECASE
        ):
            continue
        bx = _extract_xyxy(line)
        if bx is None:
            continue
        lx1, ly1, lx2, ly2 = bx
        lh = max(12.0, ly2 - ly1)
        l_cy = 0.5 * (ly1 + ly2)

        right_hits: List[Tuple[Any, Tuple[float, float, float, float]]] = []
        for other in all_lines:
            if other is line:
                continue
            obx = _extract_xyxy(other)
            if obx is None:
                continue
            vx1, vy1, vx2, vy2 = obx
            v_cy = 0.5 * (vy1 + vy2)
            v_overlap = min(ly2, vy2) - max(ly1, vy1)
            if lx2 - 4.0 <= vx1 <= lx2 + max(180.0, lh * 6.0) and (v_overlap > 2.0 or abs(v_cy - l_cy) <= lh * 0.75):
                right_hits.append((other, obx))

        # Only invoke Qwen when no high-conf gender token sits beside it
        has_high_conf_val = any(
            float(getattr(ln, "confidence", 0.0) or 0.0) >= 0.78
            and re.search(r"^(?:Male|Female|[MF])$", (getattr(ln, "text", "") or "").strip(), re.IGNORECASE)
            for ln, _ in right_hits
        )
        if has_high_conf_val:
            continue

        rx2 = max([lx2 + max(90.0, lh * 3.0)] + [b[2] for _, b in right_hits])
        ry1 = min([ly1] + [b[1] for _, b in right_hits])
        ry2 = max([ly2] + [b[3] for _, b in right_hits])

        x1 = int(max(0, lx1 - 6))
        y1 = int(max(0, ry1 - 6))
        x2 = int(min(img_w, rx2 + 12))
        y2 = int(min(img_h, ry2 + 6))
        if (x2 - x1) < 24 or (y2 - y1) < 12:
            continue
        return {
            "field_name": "gender",
            "anchor_text": txt,
            "anchor_bbox": {"x1": round(lx1, 1), "y1": round(ly1, 1), "x2": round(lx2, 1), "y2": round(ly2, 1)},
            "roi_bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "crop_dimensions": {"width": int(x2 - x1), "height": int(y2 - y1)},
            "original_row_ocr": [
                {
                    "text": (getattr(ln, "text", "") or "").strip(),
                    "confidence": round(float(getattr(ln, "confidence", 0.0) or 0.0), 4),
                    "bbox": {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]},
                }
                for ln, b in right_hits
            ],
            "trigger_reason": "low_conf_page2_gender_roi",
        }
    return None


class QwenCombFallbackRunner:
    """
    Bounded, offline-safe coordinator for localized Qwen2-VL-2B handwriting comb ROI fallback.
    """

    def __init__(
        self,
        vlm_engine: Optional[Any] = None,
        max_rois_per_document: int = 3,
        min_free_vram_mb: float = 1800.0,
    ):
        self._vlm_engine = vlm_engine
        self.max_rois_per_document = int(max(0, max_rois_per_document))
        self.min_free_vram_mb = float(min_free_vram_mb)
        self._calls_in_document = 0

    def reset_document_budget(self) -> None:
        self._calls_in_document = 0

    def _get_engine(self) -> Optional[Any]:
        if self._vlm_engine is not None:
            return self._vlm_engine
        try:
            from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine
            self._vlm_engine = LocalQwen2VLMEngine(
                quantization="auto",
                min_free_vram_mb=self.min_free_vram_mb,
            )
            return self._vlm_engine
        except Exception as exc:
            logger.warning("QwenCombFallbackRunner engine init failed: %s", exc)
            return None

    @staticmethod
    def sanitize_customer_name_output(raw_text: Optional[str]) -> Optional[str]:
        if not raw_text:
            return None
        cleaned = _ECHO_PREFIX_RE.sub("", str(raw_text).strip()).strip(" \t\r\n\"'")
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        if not cleaned or cleaned.upper() == "[ILLEGIBLE]":
            return None
        # Reject VLM coordinate/box token hallucinations such as '(45,711),(945,771)'
        if re.fullmatch(r"\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?(?:\s*,\s*\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?)+", cleaned):
            return None
        try:
            from extraction.name_engine import _is_non_customer_label, preserve_and_clean_name
            if _is_non_customer_label(cleaned):
                return None
            norm, _ = preserve_and_clean_name(cleaned)
            return norm
        except Exception:
            return cleaned

    def transcribe_roi(
        self,
        page_img_bgr: np.ndarray,
        roi_bbox: Dict[str, float],
        field_hint: str = "customer_name",
        context_hint: str = "",
        trigger_reason: str = "unresolved_comb",
    ) -> Dict[str, Any]:
        """Crops strictly the requested ROI and invokes localized Qwen2-VL-2B with budget & safety checks."""
        if page_img_bgr is None or not isinstance(page_img_bgr, np.ndarray) or page_img_bgr.size == 0:
            return {"status": "error", "error": "Invalid page image.", "text": "[ILLEGIBLE]", "confidence": 0.0}

        img_h, img_w = page_img_bgr.shape[:2]
        x1 = int(max(0, round(float(roi_bbox.get("x1", 0)))))
        y1 = int(max(0, round(float(roi_bbox.get("y1", 0)))))
        x2 = int(min(img_w, round(float(roi_bbox.get("x2", 0)))))
        y2 = int(min(img_h, round(float(roi_bbox.get("y2", 0)))))
        crop_w = max(0, x2 - x1)
        crop_h = max(0, y2 - y1)

        base_meta: Dict[str, Any] = {
            "field_hint": field_hint,
            "trigger_reason": trigger_reason,
            "roi_bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "crop_dimensions": {"width": crop_w, "height": crop_h},
            "model_id": "Qwen/Qwen2-VL-2B-Instruct",
            "is_confidence_calibrated": False,
        }

        if crop_w < 16 or crop_h < 8:
            return {**base_meta, "status": "skipped_empty_roi", "text": "[ILLEGIBLE]", "confidence": 0.0}

        if (crop_w * crop_h) >= int(img_w * img_h * 0.25) or crop_h >= int(img_h * 0.25):
            return {
                **base_meta,
                "status": "skipped_oversized_roi",
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "error": "Rejected crop exceeding localized ROI page-ratio guard.",
            }

        if self._calls_in_document >= self.max_rois_per_document:
            return {
                **base_meta,
                "status": "skipped_resource_limit",
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "error": f"Document ROI fallback budget exhausted ({self.max_rois_per_document}).",
            }

        crop_bgr = page_img_bgr[y1:y2, x1:x2]
        if not crop_has_real_handwriting_ink(crop_bgr):
            return {**base_meta, "status": "skipped_blank_roi", "text": "[ILLEGIBLE]", "confidence": 0.0}

        engine = self._get_engine()
        if engine is None or not getattr(engine, "is_available", lambda: False)():
            return {
                **base_meta,
                "status": "unavailable",
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "error": "Local Qwen2-VL-2B engine unavailable.",
            }

        self._calls_in_document += 1
        try:
            res = engine.transcribe_handwritten_comb_roi(
                crop_bgr=crop_bgr,
                field_hint=field_hint,
                context_hint="",
            )
        except Exception as exc:
            logger.warning("QwenCombFallbackRunner inference failed gracefully: %s", exc)
            return {
                **base_meta,
                "status": "error",
                "text": "[ILLEGIBLE]",
                "raw_qwen_text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "error": str(exc),
            }
        raw_text = res.get("text") or "[ILLEGIBLE]"
        if re.fullmatch(r"\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?(?:\s*,\s*\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?)+", str(raw_text).strip()):
            return {**base_meta, "status": "rejected_coordinate_echo", "text": "[ILLEGIBLE]", "raw_qwen_text": raw_text, "confidence": 0.0}
        conf = float(res.get("confidence") or 0.0)
        if res.get("status") == "extracted":
            conf = min(CONSERVATIVE_QWEN_ROI_CONFIDENCE, conf)
        return {
            **base_meta,
            **res,
            "raw_qwen_text": raw_text,
            "confidence": round(conf, 4),
        }

    def transcribe_printed_line(
        self,
        page_img_bgr: np.ndarray,
        roi_bbox: Dict[str, float],
        trigger_reason: str = "printed_proof_line_verification",
    ) -> Dict[str, Any]:
        """Crops a localized printed line ROI (e.g. dense 72 DPI Aadhaar text) and runs verbatim printed OCR."""
        if page_img_bgr is None or not isinstance(page_img_bgr, np.ndarray) or page_img_bgr.size == 0:
            return {"status": "error", "error": "Invalid page image.", "text": "[ILLEGIBLE]", "confidence": 0.0}
        img_h, img_w = page_img_bgr.shape[:2]
        x1 = int(max(0, round(float(roi_bbox.get("x1", 0)))))
        y1 = int(max(0, round(float(roi_bbox.get("y1", 0)))))
        x2 = int(min(img_w, round(float(roi_bbox.get("x2", 0)))))
        y2 = int(min(img_h, round(float(roi_bbox.get("y2", 0)))))
        crop_w = max(0, x2 - x1)
        crop_h = max(0, y2 - y1)
        base_meta: Dict[str, Any] = {
            "field_hint": "printed_line",
            "trigger_reason": trigger_reason,
            "roi_bbox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
            "crop_dimensions": {"width": crop_w, "height": crop_h},
            "model_id": "Qwen/Qwen2-VL-2B-Instruct",
            "is_confidence_calibrated": False,
        }
        if crop_w < 16 or crop_h < 8 or (crop_w * crop_h) >= int(img_w * img_h * 0.15):
            return {**base_meta, "status": "skipped_invalid_roi", "text": "[ILLEGIBLE]", "confidence": 0.0}
        engine = self._get_engine()
        if engine is None or not getattr(engine, "is_available", lambda: False)():
            return {**base_meta, "status": "unavailable", "text": "[ILLEGIBLE]", "confidence": 0.0}
        if not hasattr(engine, "transcribe_printed_line_roi"):
            return {**base_meta, "status": "unsupported", "text": "[ILLEGIBLE]", "confidence": 0.0}
        try:
            res = engine.transcribe_printed_line_roi(crop_bgr=page_img_bgr[y1:y2, x1:x2])
        except Exception as exc:
            return {**base_meta, "status": "error", "text": "[ILLEGIBLE]", "confidence": 0.0, "error": str(exc)}
        raw_text = res.get("text") or "[ILLEGIBLE]"
        if re.fullmatch(r"\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?(?:\s*,\s*\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?)+", str(raw_text).strip()):
            return {**base_meta, "status": "rejected_coordinate_echo", "text": "[ILLEGIBLE]", "raw_qwen_text": raw_text, "confidence": 0.0}
        conf = float(res.get("confidence") or 0.0)
        if res.get("status") == "extracted":
            conf = min(CONSERVATIVE_QWEN_ROI_CONFIDENCE, conf)
        return {**base_meta, **res, "raw_qwen_text": raw_text, "confidence": round(conf, 4)}
