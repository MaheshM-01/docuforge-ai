"""
DocuForge AI — Signature Intelligence & Verification Engine (Phase 14)
Detects applicant and retailer signatures, crops visual evidence, and differentiates signatures from rubber stamps.
"""

import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import cv2
import numpy as np

from handwriting.models import SignatureResult


class SignatureDetector:
    """
    Computer Vision Signature & Endorsement Detector.
    Identifies human handwritten signature patterns near formal declaration anchors.
    """

    SIGNATURE_ANCHORS = [
        "signature of applicant",
        "signature of subscriber",
        "signature of customer",
        "applicant signature",
        "subscriber signature",
        "customer signature",
        "authorized signatory",
        "authorised signatory",
        "retailer signature",
        "signature / thumb",
        "signature",
        "signatory",
        "thumb impression",
    ]

    def __init__(self, evidence_dir: Optional[Union[Path, str]] = None):
        if evidence_dir is None:
            self.evidence_dir = Path("evidence_output/signatures")
        else:
            self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

    DEFAULT_REFERENCE_DPI = 200.0

    def analyze_crop_detailed(
        self,
        crop_bgr: np.ndarray,
        nearby_label: str = "Signature",
        effective_dpi: Optional[float] = None,
    ) -> Tuple[bool, str, float, float, float, Optional[str]]:
        """
        Evaluates whether an image crop contains organic handwritten signature strokes.
        Separates clear handwritten signatures, machine-printed text / empty boxes, and
        ambiguous regions requiring manual review.
        Returns: (is_signature, status, detection_score, aspect_ratio, ink_density, rejection_reason)
          status in {"extracted", "not_detected", "needs_review"}
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return False, "not_detected", 0.0, 0.0, 0.0, "empty_crop"

        scale = (
            float(effective_dpi) / self.DEFAULT_REFERENCE_DPI
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else 1.0
        )
        min_crop_h = max(6, int(round(12.0 * scale)))
        min_crop_w = max(12, int(round(25.0 * scale)))
        max_border_thick = max(2, int(round(5.0 * scale)))
        max_rule_h = max(2.5, 6.0 * scale)
        min_cc_h = max(2, int(round(5.0 * scale)))
        printed_h_min = max(3.0, 6.0 * scale)
        printed_h_max = max(12.0, 35.0 * scale)
        printed_clause_h_max = max(12.0, 34.0 * scale)

        h, w = crop_bgr.shape[:2]
        if h < min_crop_h or w < min_crop_w:
            return False, "not_detected", 0.0, 0.0, 0.0, "crop_too_small"

        aspect_ratio = float(w) / float(h)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr.copy()

        # Genuine ink-contrast guard: near-white paper grain cannot trigger Otsu false positives
        p2, p98 = np.percentile(gray, [2, 98])
        if float(gray.min()) >= 205 and (float(p98) - float(p2)) < 35.0:
            return False, "not_detected", 0.0, round(aspect_ratio, 2), 0.0, "blank_low_contrast_crop"

        # Binarize with Otsu inverted, discarding near-white paper pixels (>= 200)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        bin_inv[gray >= 200] = 0

        # Strip clean edge-spanning straight table/frame border lines (preserve interior cursive ink)
        bin_strokes = bin_inv.copy()
        num_raw_cc, _, stats_raw, _ = cv2.connectedComponentsWithStats(bin_inv)
        if num_raw_cc > 1:
            border_mask = np.zeros_like(bin_strokes)
            for idx in range(1, num_raw_cc):
                cx = int(stats_raw[idx, cv2.CC_STAT_LEFT])
                cy = int(stats_raw[idx, cv2.CC_STAT_TOP])
                cw = int(stats_raw[idx, cv2.CC_STAT_WIDTH])
                ch = int(stats_raw[idx, cv2.CC_STAT_HEIGHT])
                # Thin horizontal border line spanning almost full crop width near top/bottom edge
                if cw >= int(0.88 * w) and ch <= max(max_border_thick, int(0.06 * h)) and (cy <= int(0.15 * h) or (cy + ch) >= int(0.85 * h)):
                    cv2.rectangle(border_mask, (cx, cy), (cx + cw, cy + ch), 255, -1)
                # Thin vertical border line spanning almost full crop height near left/right edge
                elif ch >= int(0.85 * h) and cw <= max(max_border_thick, int(0.06 * w)) and (cx <= int(0.12 * w) or (cx + cw) >= int(0.88 * w)):
                    cv2.rectangle(border_mask, (cx, cy), (cx + cw, cy + ch), 255, -1)
            bin_strokes[border_mask > 0] = 0

        ink_pixels = int(np.sum(bin_strokes > 0))
        total_pixels = h * w
        ink_density = float(ink_pixels) / float(total_pixels)

        # Signatures typically have 0.5% to 45% ink density in the bounding box
        if ink_density == 0.0:
            return False, "not_detected", 0.0, round(aspect_ratio, 2), 0.0, "blank_or_border_only"
        if ink_density < 0.005:
            if ink_density >= 0.002:
                return False, "needs_review", 0.35, round(aspect_ratio, 2), round(ink_density, 4), "faint_or_sparse_ink_ambiguous"
            return False, "not_detected", 0.10, round(aspect_ratio, 2), round(ink_density, 4), "insufficient_ink"
        if ink_density > 0.45:
            return False, "not_detected", 0.10, round(aspect_ratio, 2), round(ink_density, 4), "excessive_ink_density"

        # Color Check: Reject high-saturation stamp color ranges (purple/violet/red dense ink); preserve blue pen ink (95-135)
        mean_sat = 0.0
        if len(crop_bgr.shape) == 3:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0]
            sat = hsv[:, :, 1]
            ink_mask = bin_strokes > 0
            if np.count_nonzero(ink_mask) > 0:
                mean_hue = float(np.mean(hue[ink_mask]))
                mean_sat = float(np.mean(sat[ink_mask]))
                is_stamp_hue = (mean_hue < 20 or mean_hue > 140)
                if is_stamp_hue and mean_sat > 140 and ink_density > 0.35:
                    return False, "not_detected", 0.25, round(aspect_ratio, 2), round(ink_density, 4), "stamp_ink_color_profile"

        # Connected component complexity on interior strokes
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_strokes)
        if num_labels < 2:
            return False, "not_detected", 0.20, round(aspect_ratio, 2), round(ink_density, 4), "single_solid_or_blank"

        # Reject bare straight horizontal divider lines with no cursive handwriting above/below
        if num_labels <= 4:
            comp_areas = stats[1:, cv2.CC_STAT_AREA]
            dom_idx = int(np.argmax(comp_areas)) + 1
            dom_w = float(stats[dom_idx, cv2.CC_STAT_WIDTH])
            dom_h = float(max(1, stats[dom_idx, cv2.CC_STAT_HEIGHT]))
            if (dom_w / dom_h) > 12.0 and dom_h <= max_rule_h and ink_density < 0.03:
                return False, "not_detected", 0.15, round(aspect_ratio, 2), round(ink_density, 4), "straight_rule_line_not_signature"

        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = float(np.max(areas)) if len(areas) > 0 else 0.0
        area_ratio = max_area / float(total_pixels)

        # Machine-printed text check: reject dense uniform printed paragraphs & multi-line printed clauses
        comp_h_all = stats[1:, cv2.CC_STAT_HEIGHT]
        non_noise_h = comp_h_all[comp_h_all >= min_cc_h]
        if len(non_noise_h) >= 10:
            med_h = float(np.median(non_noise_h))
            std_h = float(np.std(non_noise_h))
            row_sums = np.sum(bin_strokes, axis=1)
            line_trans = np.diff((row_sums > 0.04 * w * 255).astype(int))
            num_text_lines = int(np.count_nonzero(line_trans > 0))
            if (num_labels > 20 and printed_h_min <= med_h <= printed_h_max and std_h < 0.85 * med_h and num_text_lines >= 3):
                return False, "not_detected", 0.15, round(aspect_ratio, 2), round(ink_density, 4), "machine_printed_text_block"
            if (printed_h_min <= med_h <= printed_clause_h_max and std_h < 0.60 * med_h and num_text_lines >= 2 and area_ratio < 0.015 and mean_sat < 45.0):
                return False, "not_detected", 0.20, round(aspect_ratio, 2), round(ink_density, 4), "machine_printed_form_clause"

        # Signature strokes typically have dominant flowing components
        if area_ratio >= 0.003:
            score = min(0.96, 0.68 + (ink_density * 0.45) + (min(3.0, aspect_ratio) * 0.07))
            return True, "extracted", round(score, 4), round(aspect_ratio, 2), round(ink_density, 4), None

        if area_ratio >= 0.0015 or (ink_density >= 0.01 and mean_sat >= 45.0):
            return False, "needs_review", 0.45, round(aspect_ratio, 2), round(ink_density, 4), "ambiguous_fragmented_strokes"

        return False, "not_detected", 0.30, round(aspect_ratio, 2), round(ink_density, 4), "below_stroke_complexity_threshold"

    def is_signature_stroke_pattern(self, crop_bgr: np.ndarray) -> Tuple[bool, float, float, float]:
        """
        Determines whether an image crop contains organic handwritten signature strokes.
        Returns (is_signature, detection_score, aspect_ratio, ink_density).
        """
        is_sig, _status, score, aspect_r, ink_dens, _reason = self.analyze_crop_detailed(crop_bgr)
        return is_sig, score, aspect_r, ink_dens

    def detect_in_crop(
        self,
        crop_bgr: np.ndarray,
        nearby_label: str = "Signature",
        effective_dpi: Optional[float] = None,
    ) -> SignatureResult:
        """Evaluates an isolated image crop directly for handwritten signature strokes."""
        sig_id = f"sig_{uuid.uuid4().hex[:8]}"
        is_sig, status, score, aspect_r, ink_dens, reason = self.analyze_crop_detailed(
            crop_bgr, nearby_label=nearby_label, effective_dpi=effective_dpi
        )
        return SignatureResult(
            signature_id=sig_id,
            detected=is_sig,
            confidence=score,
            status=status,
            is_confidence_calibrated=False,
            rejection_reason=reason,
            nearby_label=nearby_label,
            aspect_ratio=aspect_r,
            stroke_density=ink_dens,
            is_verified=(is_sig and score >= 0.75)
        )

    def detect_signature_near_anchor(
        self,
        page_image: np.ndarray,
        anchor_bbox: Dict[str, float],
        label_text: str = "Signature",
        search_region: str = "above",  # Usually signatures are placed ABOVE or RIGHT of the label line
        effective_dpi: Optional[float] = None,
    ) -> SignatureResult:
        """
        Searches designated region near a signature label anchor for handwritten pen strokes.
        Normalizes pixel search extents by `effective_dpi` relative to the 200 DPI baseline.
        """
        sig_id = f"sig_{uuid.uuid4().hex[:8]}"
        if page_image is None or page_image.size == 0:
            return SignatureResult(
                signature_id=sig_id,
                detected=False,
                confidence=0.0,
                nearby_label=label_text
            )

        scale = (
            float(effective_dpi) / self.DEFAULT_REFERENCE_DPI
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else 1.0
        )

        img_h, img_w = page_image.shape[:2]
        ax1 = int(max(0, anchor_bbox.get("x1", 0)))
        ay1 = int(max(0, anchor_bbox.get("y1", 0)))
        ax2 = int(min(img_w, anchor_bbox.get("x2", img_w)))
        ay2 = int(min(img_h, anchor_bbox.get("y2", img_h)))

        # Physical search box anchored at ~0.20" x-pad and ~0.425" above (~85px @ 200 DPI)
        pad_w = max(14, int(round(40.0 * scale)))
        above_h = max(32, int(round(85.0 * scale)))
        right_w = max(72, int(round(200.0 * scale)))
        pad_y = max(8, int(round(20.0 * scale)))
        if search_region == "above":
            sx1 = max(0, ax1 - pad_w)
            sx2 = min(img_w, ax2 + pad_w)
            sy2 = max(0, ay1)
            sy1 = max(0, ay1 - above_h)
        else:
            sx1 = max(0, ax2)
            sx2 = min(img_w, ax2 + right_w)
            sy1 = max(0, ay1 - pad_y)
            sy2 = min(img_h, ay2 + pad_y)

        if sx2 <= sx1 or sy2 <= sy1:
            return SignatureResult(
                signature_id=sig_id,
                detected=False,
                confidence=0.0,
                nearby_label=label_text
            )

        crop = page_image[sy1:sy2, sx1:sx2]
        is_sig, status, conf, aspect_r, ink_dens, reason = self.analyze_crop_detailed(
            crop, nearby_label=label_text, effective_dpi=effective_dpi
        )

        crop_path = None
        if is_sig and conf >= 0.70:
            crop_filename = f"{sig_id}.png"
            crop_file_path = self.evidence_dir / crop_filename
            cv2.imwrite(str(crop_file_path), crop)
            crop_path = str(crop_file_path)

        return SignatureResult(
            signature_id=sig_id,
            detected=is_sig,
            confidence=conf,
            status=status,
            is_confidence_calibrated=False,
            rejection_reason=reason,
            bbox={"x1": float(sx1), "y1": float(sy1), "x2": float(sx2), "y2": float(sy2)},
            crop_path=crop_path,
            nearby_label=label_text,
            aspect_ratio=aspect_r,
            stroke_density=ink_dens,
            is_verified=(is_sig and conf >= 0.75)
        )
