"""
DocuForge Enterprise Telecom KYC - Optical Mark Recognition (OMR) Subsystem
Detects checkmarks, crosses [x], and ticks in form checkboxes using pixel density and contour metrics.
"""

from typing import Tuple
import cv2
import numpy as np

from enterprise_kyc_extractor.core.interfaces import IOMRDetector


class OMRCheckboxDetector(IOMRDetector):
    """Concrete implementation of IOMRDetector for telecom subscriber status & gender checkboxes."""

    @classmethod
    def evaluate_checkbox(
        cls,
        roi: np.ndarray,
        checked_threshold: float = 0.15,
        border_crop_pct: float = 0.18
    ) -> Tuple[bool, float]:
        """
        Determines whether a checkbox is marked ([x], [v], tick, or filled) vs unselected.
        
        Args:
            roi: Checkbox image patch.
            checked_threshold: Minimum ink density to qualify as checked.
            border_crop_pct: Percentage to crop off outer checkbox border to avoid false positives.
        """
        if roi is None or roi.size == 0:
            return False, 0.0

        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        h, w = gray.shape[:2]
        pad_x = int(w * border_crop_pct)
        pad_y = int(h * border_crop_pct)

        # Crop out the printed box borders
        inner = gray[pad_y:max(pad_y + 1, h - pad_y), pad_x:max(pad_x + 1, w - pad_x)]
        if inner.size == 0:
            return False, 0.0

        # Adaptive thresholding to detect pen ink
        thresh = cv2.adaptiveThreshold(
            inner,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2
        )

        ink_pixels = np.count_nonzero(thresh)
        total_pixels = thresh.size
        density = ink_pixels / float(total_pixels)

        # Check for contour features (diagonal stroke or tick contour)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        has_significant_stroke = any(cv2.contourArea(c) > (total_pixels * 0.03) for c in contours)

        is_checked = (density >= checked_threshold) or (has_significant_stroke and density >= 0.08)
        confidence = min(1.0, 0.80 + (density * 1.5)) if is_checked else max(0.0, 1.0 - (density * 2.0))

        return bool(is_checked), float(round(confidence, 4))

    @classmethod
    def evaluate_checkbox_v2(
        cls,
        roi: np.ndarray,
        border_crop_pct: float = 0.18
    ) -> Tuple[bool, float, float, float]:
        """
        Evaluates checkbox ink mark using Dual-Channel (Grayscale + Blue Chrominance) analysis.
        Returns:
            - is_marked (bool): Whether checkbox contains pen marks.
            - confidence (float): 0.0 to 1.0 confidence score.
            - density (float): Ink pixel ratio inside inner core.
            - stroke_area (float): Maximum single contour area inside core.
        """
        if roi is None or roi.size == 0:
            return False, 0.0, 0.0, 0.0

        h, w = roi.shape[:2]
        pad_x = int(w * border_crop_pct)
        pad_y = int(h * border_crop_pct)

        # 1. Inner core extraction to eliminate printed bounding box edges
        inner = roi[pad_y:max(pad_y + 1, h - pad_y), pad_x:max(pad_x + 1, w - pad_x)]
        if inner.size == 0:
            return False, 0.0, 0.0, 0.0

        # 2. Channel A: Background delta thresholding (dark pen ink / pencil)
        if len(inner.shape) == 3:
            gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        else:
            gray = inner.copy()

        bg_level = float(np.median(gray))
        # Ink must be darker than local paper background by at least 35 intensity levels
        dark_ink = (gray < (bg_level - 35)) & (gray < 165)

        # 3. Channel B: Blue Chrominance Difference (Blue ballpoint pen)
        if len(inner.shape) == 3:
            b, g, r = cv2.split(inner.astype(np.int16))
            blue_diff = np.clip(b - np.maximum(r, g), 0, 255)
            blue_ink = blue_diff > 16
            combined_ink_bool = dark_ink | blue_ink
        else:
            combined_ink_bool = dark_ink

        combined_ink = combined_ink_bool.astype(np.uint8) * 255

        ink_pixels = int(np.count_nonzero(combined_ink))
        total_pixels = combined_ink.size
        density = float(ink_pixels / float(total_pixels))

        # 4. Contour Stroke Analysis (checks for diagonal tick mark or [x])
        contours, _ = cv2.findContours(combined_ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stroke_area = float(max([cv2.contourArea(c) for c in contours], default=0.0))
        has_stroke = stroke_area > (total_pixels * 0.035)

        is_marked = bool((density >= 0.12) or (has_stroke and density >= 0.06))
        confidence = float(min(1.0, 0.75 + (density * 1.6)) if is_marked else max(0.0, 1.0 - (density * 2.2)))

        return is_marked, round(confidence, 4), round(density, 4), round(stroke_area, 2)
