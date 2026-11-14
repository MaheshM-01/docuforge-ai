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
