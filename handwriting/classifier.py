"""
DocuForge AI — Text-Type Classifier (Phase 14)
Classifies document image crops and text zones into PRINTED, HANDWRITTEN, SIGNATURE, and STAMP_OR_SEAL.
Leverages stroke-width variance, edge orientation entropy, and color saturation heuristics.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional
from handwriting.models import TextZoneType, StrokeQuality


class TextTypeClassifier:
    """
    Computer Vision Text-Type and Stroke Adjudicator.
    Differentiates machine-printed text from unconstrained handwriting,
    constrained box lettering, and official rubber stamps/signatures.
    """

    def __init__(
        self,
        swv_threshold: float = 0.38,
        entropy_threshold: float = 2.4,
        min_ink_density: float = 0.02
    ):
        self.swv_threshold = swv_threshold
        self.entropy_threshold = entropy_threshold
        self.min_ink_density = min_ink_density

    DEFAULT_REFERENCE_DPI = 200.0

    def classify_crop(
        self,
        crop_bgr: np.ndarray,
        effective_dpi: Optional[float] = None,
    ) -> Tuple[TextZoneType, float, StrokeQuality]:
        """
        Analyzes pixel morphology to determine if a text crop is printed, handwritten, or signature.
        Returns (TextZoneType, confidence, StrokeQuality).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return TextZoneType.UNKNOWN, 0.0, StrokeQuality.ILLEGIBLE

        scale = (
            float(effective_dpi) / self.DEFAULT_REFERENCE_DPI
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else 1.0
        )
        area_scale = scale * scale
        min_dim = max(4, int(round(8.0 * scale)))
        min_sat_px = max(4, int(round(10.0 * area_scale)))
        min_skel_px = max(4, int(round(10.0 * area_scale)))
        min_edge_px = max(8, int(round(20.0 * area_scale)))

        h, w = crop_bgr.shape[:2]
        if h < min_dim or w < min_dim:
            return TextZoneType.UNKNOWN, 0.0, StrokeQuality.ILLEGIBLE

        # 1. Grayscale & Binarization
        if len(crop_bgr.shape) == 3:
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop_bgr.copy()

        # Otsu binarization inverted (ink = 255, background = 0)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        ink_pixels = np.sum(bin_inv > 0)
        total_pixels = h * w
        ink_ratio = float(ink_pixels) / float(total_pixels)

        if ink_ratio < self.min_ink_density:
            return TextZoneType.PRINTED, 0.50, StrokeQuality.FAINT

        # 2. Color Check for Rubber Stamps (HSV saturation on ink pixels)
        if len(crop_bgr.shape) == 3 and crop_bgr.shape[2] == 3:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            sat_ink = sat[bin_inv > 0]
            if len(sat_ink) > min_sat_px:
                high_sat_ratio = float(np.sum(sat_ink > 40)) / float(len(sat_ink))
                if high_sat_ratio > 0.40 and ink_ratio >= 0.01:
                    # High color saturation ink indicative of rubber stamp or seal
                    return TextZoneType.STAMP_OR_SEAL, 0.92, StrokeQuality.CLEAR

        # 3. Stroke Width Variance (SWV) via Distance Transform
        dist = cv2.distanceTransform(bin_inv, cv2.DIST_L2, 3)
        skeleton = dist[dist > 0]

        if len(skeleton) > min_skel_px:
            mean_sw = float(np.mean(skeleton))
            std_sw = float(np.std(skeleton))
            swv = std_sw / (mean_sw + 1e-5)
        else:
            swv = 0.20

        # 4. Edge Direction Entropy (EDE)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude, angle = cv2.cartToPolar(sobel_x, sobel_y, angleInDegrees=True)

        # Focus on significant edge pixels
        mag_thresh = np.mean(magnitude) * 1.5
        edge_angles = angle[magnitude > mag_thresh]

        if len(edge_angles) > min_edge_px:
            hist, _ = np.histogram(edge_angles, bins=18, range=(0, 180), density=True)
            hist = hist[hist > 0]
            entropy = float(-np.sum(hist * np.log2(hist)))
        else:
            entropy = 1.5

        # 5. Aspect Ratio & Connected Components (Signature heuristics)
        aspect_ratio = float(w) / float(h)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_inv)

        # Signature pattern: broad horizontal span, few flowing cursive components (pen down)
        # Note: discrete machine letters (num_labels > 8) indicate printed text lines
        if aspect_ratio >= 1.6 and 2 <= num_labels <= 6 and swv > 0.28 and entropy > 1.8:
            return TextZoneType.SIGNATURE, 0.90, StrokeQuality.CLEAR

        # 6. Adjudicate Printed vs Handwritten
        # Machine typography has low SWV (<0.32) and low directional entropy
        if swv >= self.swv_threshold or entropy >= self.entropy_threshold:
            # Handwritten stroke detected
            conf = min(0.98, 0.65 + (swv * 0.4) + (entropy * 0.05))
            stroke_q = StrokeQuality.CLEAR
            if ink_ratio < 0.04:
                stroke_q = StrokeQuality.FAINT
            elif swv > 0.70:
                stroke_q = StrokeQuality.BROKEN
            return TextZoneType.HANDWRITTEN, conf, stroke_q
        else:
            # Uniform stroke width & orientation indicative of machine typography
            conf = min(0.98, 0.75 + (1.0 - swv) * 0.2)
            return TextZoneType.PRINTED, conf, StrokeQuality.CLEAR
