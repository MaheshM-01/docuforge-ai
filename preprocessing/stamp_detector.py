"""
Universal AI Document Intelligence Platform — Ink Stamp & Seal Detector
Extracts circular, elliptical, and rectangular retailer/distributor/official
ink stamps from scanned forms using HSV color segmentation and contour analysis.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

class StampDetectionResult:
    def __init__(
        self,
        stamp_type: str,
        bounding_box: Tuple[int, int, int, int],  # x, y, w, h
        contour_area: float,
        circularity: float,
        aspect_ratio: float,
        dominant_ink_color: str,
        cropped_roi: np.ndarray,
        extracted_text: Optional[str] = None,
        confidence: float = 0.0,
    ):
        self.stamp_type = stamp_type
        self.bounding_box = bounding_box
        self.contour_area = contour_area
        self.circularity = circularity
        self.aspect_ratio = aspect_ratio
        self.dominant_ink_color = dominant_ink_color
        self.cropped_roi = cropped_roi
        self.extracted_text = extracted_text
        self.confidence = confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stamp_type": self.stamp_type,
            "bounding_box": {
                "x": self.bounding_box[0],
                "y": self.bounding_box[1],
                "width": self.bounding_box[2],
                "height": self.bounding_box[3],
            },
            "contour_area": round(self.contour_area, 2),
            "circularity": round(self.circularity, 3),
            "dominant_ink_color": self.dominant_ink_color,
            "extracted_text": self.extracted_text,
            "confidence": round(self.confidence, 4),
        }

class StampDetector:
    """Detects ink stamps on official telecom, legal, and government forms."""

    def __init__(self, min_area: float = 1200.0, max_area_ratio: float = 0.35):
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio

    def detect_stamps(
        self,
        bgr_image: np.ndarray,
        is_cropped_roi: Optional[bool] = None,
    ) -> List[StampDetectionResult]:
        """Detect ink stamp regions on a document image or tightly-cropped visual ROI."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        h, w = bgr_image.shape[:2]
        total_area = h * w
        # Tightly cropped ROI boxes (<= 750px max side or explicitly flagged) naturally have stamps
        # spanning up to pi/4 (~78.5%) of the crop area, unlike full document pages.
        if is_cropped_roi is None:
            is_cropped_roi = max(h, w) <= 750
        effective_max_ratio = max(self.max_area_ratio, 0.88) if is_cropped_roi else self.max_area_ratio
        max_allowed_area = total_area * effective_max_ratio

        # Convert to HSV color space for ink color isolation
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

        # Indian official stamps use violet, purple, blue, or magenta ink
        # Violet/Blue mask
        lower_blue = np.array([90, 35, 35])
        upper_blue = np.array([160, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # Red / Magenta ink mask (spans 0-10 and 165-180)
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([165, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.bitwise_or(
            cv2.inRange(hsv, lower_red1, upper_red1),
            cv2.inRange(hsv, lower_red2, upper_red2)
        )

        combined_mask = cv2.bitwise_or(mask_blue, mask_red)

        # Morphological closing to connect fragmented stamp letters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        results: List[StampDetectionResult] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > max_allowed_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = float(bw) / float(bh) if bh > 0 else 1.0

            # Filter out extreme horizontal or vertical grid lines
            if aspect_ratio > 6.0 or aspect_ratio < 0.15:
                continue

            perimeter = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0

            # Reject sparse stray pen slashes / single handwritten initials that mimic low-circularity contours
            roi_raw = combined_mask[y:y+bh, x:x+bw]
            fill_raw = float(np.count_nonzero(roi_raw)) / float(max(1, bw * bh))
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = float(area) / max(1.0, hull_area)
            if circularity < 0.22 and fill_raw < 0.25 and solidity < 0.50:
                continue

            # Classify stamp shape
            if circularity > 0.55:
                stamp_type = "circular_official_seal"
            elif 0.35 <= circularity <= 0.55:
                stamp_type = "oval_or_curved_stamp"
            else:
                stamp_type = "rectangular_retailer_stamp"

            # Determine dominant ink
            roi_blue_pixels = np.count_nonzero(mask_blue[y:y+bh, x:x+bw])
            roi_red_pixels = np.count_nonzero(mask_red[y:y+bh, x:x+bw])
            dominant_color = "violet_blue" if roi_blue_pixels >= roi_red_pixels else "red_magenta"

            # Crop region with safety margin
            pad_x = int(bw * 0.05)
            pad_y = int(bh * 0.05)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(w, x + bw + pad_x)
            y1 = min(h, y + bh + pad_y)
            cropped_roi = bgr_image[y0:y1, x0:x1]

            results.append(StampDetectionResult(
                stamp_type=stamp_type,
                bounding_box=(x, y, bw, bh),
                contour_area=area,
                circularity=circularity,
                aspect_ratio=aspect_ratio,
                dominant_ink_color=dominant_color,
                cropped_roi=cropped_roi,
                confidence=min(1.0, 0.5 + (area / 10000.0) * 0.5),
            ))

        # Sort stamps by area descending
        results.sort(key=lambda s: s.contour_area, reverse=True)
        return results
