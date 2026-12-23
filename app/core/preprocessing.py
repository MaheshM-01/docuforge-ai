"""
DocuForge AI - Advanced Image Preprocessing Subsystem
Applies bilateral filtering, Hough line deskewing, CLAHE contrast adaptation, and binarization.
"""

import math
import logging
from typing import List, Tuple
import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger("DocuForge.Preprocessing")


class ImagePreprocessor:
    def __init__(
        self,
        target_dpi: int = settings.PREPROCESS_TARGET_DPI,
        deskew_min_angle: float = settings.DESKEW_MIN_ANGLE,
        deskew_max_angle: float = settings.DESKEW_MAX_ANGLE,
        clahe_clip_limit: float = settings.CLAHE_CLIP_LIMIT,
        clahe_grid_size: int = settings.CLAHE_GRID_SIZE,
    ):
        self.target_dpi = target_dpi
        self.deskew_min_angle = deskew_min_angle
        self.deskew_max_angle = deskew_max_angle
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

    def process(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        if image is None or image.size == 0:
            raise ValueError("Input image array is empty or None")

        steps_applied: List[str] = []

        # 1. Grayscale Conversion
        if len(image.shape) == 3:
            if image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            steps_applied.append("grayscale")
        else:
            gray = image.copy()

        # 2. Edge-Preserving Denoising
        denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
        steps_applied.append("bilateral_denoise")

        # 3. Deskew Correction
        deskewed, angle = self._deskew(denoised)
        if abs(angle) >= self.deskew_min_angle:
            steps_applied.append(f"deskew_{angle:.2f}deg")
        else:
            steps_applied.append("deskew_neutral")

        # 4. Contrast Adaptation (CLAHE)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_grid_size, self.clahe_grid_size)
        )
        enhanced = clahe.apply(deskewed)
        steps_applied.append("clahe_enhance")

        # 5. Adaptive vs Otsu Binarization
        binarized = self._binarize(enhanced)
        steps_applied.append("adaptive_binarize")

        # 6. Border Removal
        cleaned = self._remove_borders(binarized)
        steps_applied.append("border_clean")

        # 7. DPI Normalization / Upscaling
        upscaled, scaled = self._normalize_dpi(cleaned)
        if scaled:
            steps_applied.append("dpi_upscale")

        return upscaled, steps_applied

    def _deskew(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=120,
            minLineLength=80,
            maxLineGap=12
        )

        if lines is None or len(lines) == 0:
            return image, 0.0

        angles: List[float] = []
        for line in np.reshape(lines, (-1, 4)):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            if -self.deskew_max_angle <= angle <= self.deskew_max_angle:
                angles.append(angle)

        if not angles:
            return image, 0.0

        median_angle = float(np.median(angles))
        if abs(median_angle) < self.deskew_min_angle:
            return image, median_angle

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated, median_angle

    def _binarize(self, image: np.ndarray) -> np.ndarray:
        # Evaluate Otsu threshold first
        _, otsu = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_pixel_ratio = np.count_nonzero(otsu == 0) / float(otsu.size)

        # Standard document text typically consumes 5% to 35% of page pixels
        if 0.05 <= dark_pixel_ratio <= 0.35:
            return otsu

        # If Otsu suffers from dark shadows or color paper, fallback to Gaussian Adaptive
        adaptive = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=4
        )
        return adaptive

    def _remove_borders(self, image: np.ndarray) -> np.ndarray:
        inverted = cv2.bitwise_not(image)
        contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image

        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)

        img_h, img_w = image.shape[:2]
        area_coverage = (w * h) / float(img_w * img_h)

        # Only crop if contour covers at least 70% of document (safe bounding)
        if area_coverage >= 0.70 and (x > 5 or y > 5 or (x + w) < img_w - 5 or (y + h) < img_h - 5):
            pad = 8
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(img_w, x + w + pad)
            y1 = min(img_h, y + h + pad)
            return image[y0:y1, x0:x1]

        return image

    def _normalize_dpi(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        h, w = image.shape[:2]
        # Standard A4 width is 8.27 inches
        estimated_dpi = w / 8.27
        if estimated_dpi < 180.0:
            scale = self.target_dpi / max(100.0, estimated_dpi)
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return upscaled, True

        return image, False

