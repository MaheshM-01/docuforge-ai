"""
Universal AI Document Intelligence Platform — Advanced Image Quality Intelligence
Multi-metric computer vision analyzer implementing Tenengrad sharpness, Laplacian variance,
RMS & local contrast, noise estimation, text visibility, and defect diagnostic profiling.
"""

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import ImageQualityMetrics, DefectType
from configs.logging_config import logger


class AdvancedQualityAnalyzer:
    """
    Intelligent multi-dimensional document image quality assessor.
    Combines gradient energy, intensity distributions, spatial variance,
    and frequency noise to diagnose defects and score OCR readiness.
    """

    def __init__(
        self,
        blur_threshold: float = 120.0,
        contrast_threshold: float = 35.0,
        noise_threshold: float = 10.0,
        border_threshold: float = 0.12,
    ):
        self.blur_threshold = blur_threshold
        self.contrast_threshold = contrast_threshold
        self.noise_threshold = noise_threshold
        self.border_threshold = border_threshold

    def analyze(self, image: np.ndarray) -> ImageQualityMetrics:
        """
        Execute comprehensive multi-metric quality assessment on an image array (BGR or Grayscale).
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is None or empty array")

        # Ensure grayscale representation for mathematical operations
        if len(image.shape) == 3:
            if image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        h, w = gray.shape[:2]
        total_pixels = float(h * w)

        # -------------------------------------------------------------
        # 1. Laplacian Variance (Standard Blur Metric)
        # -------------------------------------------------------------
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(laplacian.var())

        # -------------------------------------------------------------
        # 2. Tenengrad Sharpness Measurement (Gradient Power)
        # -------------------------------------------------------------
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag_sq = sobel_x**2 + sobel_y**2
        tenengrad_threshold = 100.0
        tenengrad_sharpness = float(np.mean(grad_mag_sq[grad_mag_sq > tenengrad_threshold])) if np.any(grad_mag_sq > tenengrad_threshold) else 0.0

        # -------------------------------------------------------------
        # 3. RMS Global Contrast & Local Patch Contrast
        # -------------------------------------------------------------
        rms_contrast = float(np.std(gray))

        # Local patch contrast (8x8 grid patch standard deviation mean)
        patch_h = max(8, h // 8)
        patch_w = max(8, w // 8)
        local_stds = []
        for r in range(0, h - patch_h + 1, patch_h):
            for c in range(0, w - patch_w + 1, patch_w):
                patch = gray[r:r + patch_h, c:c + patch_w]
                local_stds.append(float(np.std(patch)))
        local_contrast = float(np.mean(local_stds)) if local_stds else rms_contrast

        # -------------------------------------------------------------
        # 4. Brightness & Histogram Clipping Analysis
        # -------------------------------------------------------------
        mean_brightness = float(np.mean(gray))
        shadow_pixels = np.count_nonzero(gray < 15)
        highlight_pixels = np.count_nonzero(gray > 240)
        shadow_clipping_pct = float((shadow_pixels / total_pixels) * 100.0)
        highlight_clipping_pct = float((highlight_pixels / total_pixels) * 100.0)

        # -------------------------------------------------------------
        # 5. High-Frequency Noise Estimation (MAD of Laplacian)
        # -------------------------------------------------------------
        # Donoho-Johnstone MAD noise estimator on high frequencies
        abs_lap = np.abs(laplacian)
        noise_estimate = float(np.median(abs_lap) / 0.6745)

        # -------------------------------------------------------------
        # 6. Edge Density & Text Visibility Estimation
        # -------------------------------------------------------------
        edges = cv2.Canny(gray, 50, 150)
        edge_pixel_count = np.count_nonzero(edges)
        edge_density = float(edge_pixel_count / total_pixels)

        # Text visibility: contrast of dilated edge region vs non-edge background
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_edges = cv2.dilate(edges, kernel)
        edge_mask = dilated_edges > 0
        non_edge_mask = ~edge_mask

        if np.any(edge_mask) and np.any(non_edge_mask):
            text_mean = float(np.mean(gray[edge_mask]))
            bg_mean = float(np.mean(gray[non_edge_mask]))
            text_visibility_score = float(abs(bg_mean - text_mean))
        else:
            text_visibility_score = float(rms_contrast)

        # -------------------------------------------------------------
        # 7. Document Border Noise Detection (Perimeter Dark Pixels)
        # -------------------------------------------------------------
        margin_y = max(2, int(h * 0.03))
        margin_x = max(2, int(w * 0.03))
        top_strip = gray[:margin_y, :]
        bottom_strip = gray[-margin_y:, :]
        left_strip = gray[:, :margin_x]
        right_strip = gray[:, -margin_x:]

        border_pixels = (
            np.count_nonzero(top_strip < 40)
            + np.count_nonzero(bottom_strip < 40)
            + np.count_nonzero(left_strip < 40)
            + np.count_nonzero(right_strip < 40)
        )
        total_border_area = (
            top_strip.size + bottom_strip.size + left_strip.size + right_strip.size
        )
        border_noise_ratio = float(border_pixels / float(total_border_area)) if total_border_area > 0 else 0.0

        # -------------------------------------------------------------
        # 8. Resolution Adequacy Scoring
        # -------------------------------------------------------------
        # Estimated based on standard A4 width (8.27 in) or ID width (3.37 in)
        estimated_dpi = int(round(w / 8.27)) if w > 1000 else int(round(w / 3.37))

        # -------------------------------------------------------------
        # 9. Defect Diagnosis Profiling
        # -------------------------------------------------------------
        defects: List[DefectType] = []

        if lap_var < self.blur_threshold:
            defects.append(DefectType.MOTION_BLUR)

        if rms_contrast < self.contrast_threshold:
            defects.append(DefectType.LOW_CONTRAST)

        if shadow_clipping_pct > 12.0 or highlight_clipping_pct > 15.0 or abs(local_contrast - rms_contrast) > 25.0:
            defects.append(DefectType.UNEVEN_ILLUMINATION)

        if shadow_clipping_pct > 20.0:
            defects.append(DefectType.DARK_SHADOWS)

        if noise_estimate > self.noise_threshold:
            defects.append(DefectType.GAUSSIAN_NOISE)

        if text_visibility_score < 25.0:
            defects.append(DefectType.FADED_TEXT)

        if estimated_dpi < 180:
            defects.append(DefectType.LOW_RESOLUTION)

        # M-2 FIX: Only flag HEAVY_BORDER when ≥3 of the 4 perimeter margins
        # are individually dark (>50% dark pixels at < 60 intensity).
        # This prevents a single dark header/footer from triggering a false
        # positive that would erase content in clean_borders().
        if border_noise_ratio > self.border_threshold:
            margin_dark = [
                bool(np.mean(top_strip) < 60),
                bool(np.mean(bottom_strip) < 60),
                bool(np.mean(left_strip) < 60),
                bool(np.mean(right_strip) < 60),
            ]
            if sum(margin_dark) >= 3:
                defects.append(DefectType.HEAVY_BORDER)

        # -------------------------------------------------------------
        # 10. Composite Quality Score (0..100)
        # -------------------------------------------------------------
        # Weighted blend of sharpness, contrast, visibility, noise penalty, and DPI
        sharpness_subscore = min(100.0, (lap_var / 300.0) * 100.0)
        contrast_subscore = min(100.0, (rms_contrast / 65.0) * 100.0)
        visibility_subscore = min(100.0, (text_visibility_score / 60.0) * 100.0)
        noise_penalty = max(0.0, min(30.0, (noise_estimate - 5.0) * 2.0))
        dpi_subscore = min(100.0, (estimated_dpi / 300.0) * 100.0)

        composite = (
            0.35 * sharpness_subscore
            + 0.25 * contrast_subscore
            + 0.20 * visibility_subscore
            + 0.20 * dpi_subscore
            - noise_penalty
        )
        composite_score = round(max(0.0, min(100.0, composite)), 2)

        return ImageQualityMetrics(
            laplacian_variance=round(lap_var, 2),
            tenengrad_sharpness=round(tenengrad_sharpness, 2),
            rms_contrast=round(rms_contrast, 2),
            local_contrast=round(local_contrast, 2),
            mean_brightness=round(mean_brightness, 2),
            shadow_clipping_pct=round(shadow_clipping_pct, 2),
            highlight_clipping_pct=round(highlight_clipping_pct, 2),
            noise_estimate=round(noise_estimate, 2),
            text_visibility_score=round(text_visibility_score, 2),
            edge_density=round(edge_density, 4),
            estimated_dpi=estimated_dpi,
            border_noise_ratio=round(border_noise_ratio, 3),
            composite_score=composite_score,
            detected_defects=defects,
        )
