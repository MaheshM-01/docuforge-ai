"""
Universal AI Document Intelligence Platform — Optical Mark Recognition (OMR) Detector
Detects square checkboxes and circular radio options, measures ink fill-density,
associates nearby OCR label anchors, and classifies states: CHECKED / UNCHECKED / AMBIGUOUS.
Never silently forces a decision on uncertain marks.
"""

import math
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from ocr.models import OCRPageResult, OCRWord
from extraction.models import CheckboxState, CheckboxShape, ExtractedCheckbox
from configs.logging_config import logger


class OMRDetector:
    """
    Precision OMR Checkbox and Radio Button Detector.
    Uses contour geometry, circularity metrics, and adaptive interior ink density.
    Never relies on a single hardcoded threshold; explicitly exposes fill density and confidence.
    """

    def __init__(
        self,
        checked_threshold: float = 0.22,
        unchecked_threshold: float = 0.06,
        min_box_size: int = 12,
        max_box_size: int = 55,
        label_search_distance_px: float = 180.0,
    ):
        self.checked_threshold = checked_threshold
        self.unchecked_threshold = unchecked_threshold
        self.min_box_size = min_box_size
        self.max_box_size = max_box_size
        self.label_search_distance_px = label_search_distance_px

    @staticmethod
    def _map_bbox_safely(
        preprocessed_page: Optional[PreprocessedDocumentPage],
        bbox: Tuple[float, float, float, float],
        shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[float, float, float, float]:
        if preprocessed_page is None:
            return bbox
        if getattr(preprocessed_page, "_coord_mapper", None) is None:
            if shape is not None:
                from preprocessing.coordinate_mapper import CoordinateMapper
                preprocessed_page.attach_coordinate_mapper(CoordinateMapper(shape))
                return preprocessed_page.map_bbox_to_original(bbox, clamp=True)
            return bbox
        try:
            return preprocessed_page.map_bbox_to_original(bbox, clamp=True)
        except Exception:
            return bbox

    def detect_checkboxes(
        self,
        image_bgr_or_gray: np.ndarray,
        ocr_result: Optional[OCRPageResult] = None,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
    ) -> List[ExtractedCheckbox]:
        """
        Detect checkboxes and radio options on a document page.

        Args:
            image_bgr_or_gray: Input preprocessed image array (300 DPI).
            ocr_result: Optional OCRPageResult to associate nearby label text.
            preprocessed_page: PreprocessedDocumentPage for original coordinate mapping.

        Returns:
            List of ExtractedCheckbox instances.
        """
        if image_bgr_or_gray is None or image_bgr_or_gray.size == 0:
            return []

        h, w = image_bgr_or_gray.shape[:2]
        gray = (
            cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if len(image_bgr_or_gray.shape) == 3
            else image_bgr_or_gray.copy()
        )

        # Inverted adaptive thresholding (black marks on white page become white foreground)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        detected_checkboxes: List[ExtractedCheckbox] = []
        cb_index = 1
        seen_centers: List[Tuple[float, float]] = []

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)

            # Checkbox size constraints
            if not (self.min_box_size <= bw <= self.max_box_size and self.min_box_size <= bh <= self.max_box_size):
                continue

            aspect_ratio = float(bw) / float(bh)
            if not (0.75 <= aspect_ratio <= 1.35):
                continue

            # Deduplicate concentric inner/outer box contours (within 6px)
            center = (x + bw / 2.0, y + bh / 2.0)
            if any(math.hypot(center[0] - sc[0], center[1] - sc[1]) < 6.0 for sc in seen_centers):
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.04 * peri, True)
            area = cv2.contourArea(c)

            # Circularity metric: 4 * pi * Area / (Perimeter^2)
            circularity = (4.0 * math.pi * area) / (peri * peri) if peri > 0 else 0.0
            is_circular = (circularity > 0.75) and (len(approx) > 5)
            shape_type = CheckboxShape.CIRCULAR if is_circular else CheckboxShape.SQUARE

            # Shape confidence
            if is_circular:
                shape_conf = min(1.0, circularity)
            else:
                # Square confidence: area ratio vs bounding rect
                rect_area = float(bw * bh)
                fill_ratio = area / rect_area if rect_area > 0 else 0.0
                shape_conf = max(0.50, min(1.0, 1.0 - abs(fill_ratio - 1.0)))

            # Measure ink fill density inside the interior (erode 3px border to avoid border pixels)
            pad_x = max(2, int(bw * 0.20))
            pad_y = max(2, int(bh * 0.20))
            inner_x0 = x + pad_x
            inner_y0 = y + pad_y
            inner_x1 = max(inner_x0 + 1, x + bw - pad_x)
            inner_y1 = max(inner_y0 + 1, y + bh - pad_y)

            inner_roi = thresh[inner_y0:inner_y1, inner_x0:inner_x1]
            inner_area = float((inner_x1 - inner_x0) * (inner_y1 - inner_y0))
            dark_pixels = np.count_nonzero(inner_roi > 0)
            fill_density = (dark_pixels / inner_area) if inner_area > 0 else 0.0

            # Classify state
            if fill_density >= self.checked_threshold:
                state = CheckboxState.CHECKED
                mark_conf = min(0.99, max(0.70, (fill_density - self.checked_threshold) / 0.50 + 0.70))
            elif fill_density <= self.unchecked_threshold:
                state = CheckboxState.UNCHECKED
                mark_conf = min(0.99, max(0.75, (self.unchecked_threshold - fill_density) / self.unchecked_threshold * 0.25 + 0.75))
            else:
                # Between unchecked and checked thresholds -> AMBIGUOUS
                state = CheckboxState.AMBIGUOUS
                mark_conf = 0.50

            # Find nearby label text from OCR tokens
            nearby_label = self._find_nearby_label(
                box=(float(x), float(y), float(bw), float(bh)),
                ocr_result=ocr_result,
            )

            cb_proc_bbox = (float(x), float(y), float(bw), float(bh))
            cb_orig_bbox = self._map_bbox_safely(preprocessed_page, cb_proc_bbox, (h, w))

            seen_centers.append(center)
            checkbox_obj = ExtractedCheckbox(
                checkbox_id=f"cb_{cb_index}",
                shape=shape_type,
                state=state,
                fill_density=round(fill_density, 4),
                shape_confidence=round(shape_conf, 4),
                mark_confidence=round(mark_conf, 4),
                nearby_label=nearby_label,
                bbox_processed=cb_proc_bbox,
                bbox_original=cb_orig_bbox,
            )
            detected_checkboxes.append(checkbox_obj)
            cb_index += 1

        return detected_checkboxes

    def _find_nearby_label(
        self,
        box: Tuple[float, float, float, float],
        ocr_result: Optional[OCRPageResult],
    ) -> Optional[str]:
        """Find OCR text label immediately to the right (or left) of the checkbox."""
        if ocr_result is None or not ocr_result.words:
            return None

        bx, by, bw, bh = box
        b_cy = by + bh / 2.0

        candidates: List[Tuple[float, str]] = []

        for w in ocr_result.words:
            wx, wy, ww, wh = w.bbox_processed
            w_cy = wy + wh / 2.0

            # Vertical band alignment: word vertical center must align with checkbox
            if abs(w_cy - b_cy) <= max(bh * 0.8, 15.0):
                # Primarily look to the right of the checkbox
                dist_right = wx - (bx + bw)
                if 0 <= dist_right <= self.label_search_distance_px:
                    candidates.append((dist_right, w.text))
                # Look immediately to the left
                dist_left = bx - (wx + ww)
                if 0 <= dist_left <= 40.0:
                    candidates.append((dist_left + 200.0, w.text))

        if candidates:
            # Sort by proximity
            candidates.sort(key=lambda c: c[0])
            # Take closest 1-3 words
            label_text = " ".join(c[1] for c in candidates[:3])
            return label_text.strip() or None

        return None

