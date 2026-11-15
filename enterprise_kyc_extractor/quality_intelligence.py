"""
DocuForge Enterprise Telecom KYC - Document Quality Intelligence Subsystem
Phase Four: Measures blur, sharpness, noise, resolution, contrast, and estimates readability.
Classifies document quality to dynamically route preprocessing and OCR pipelines.
"""

import cv2
import numpy as np
from enum import Enum
from typing import Dict, Any, Tuple


class QualityGrade(str, Enum):
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    MODERATE = "MODERATE"
    POOR = "POOR"
    SEVERELY_DEGRADED = "SEVERELY_DEGRADED"


class DocumentQualityIntelligence:
    """
    Evaluates physical and optical degradation metrics of incoming document images.
    Provides diagnostic scores and recommends adaptive enhancement pipelines.
    """

    @classmethod
    def analyze_quality(cls, image: np.ndarray) -> Dict[str, Any]:
        """
        Computes Laplacian variance (blur), noise estimation, contrast, brightness,
        and estimated DPI to assign an overall QualityGrade.
        """
        if image is None or image.size == 0:
            return {
                "quality_grade": QualityGrade.SEVERELY_DEGRADED.value,
                "blur_score": 0.0,
                "noise_score": 100.0,
                "contrast_score": 0.0,
                "brightness_score": 0.0,
                "estimated_dpi": 0,
                "readability_index": 0.0,
                "is_severely_degraded": True,
                "recommended_pipeline": "HIGH_ENHANCEMENT_WITH_HITL_ESCALATION"
            }

        # Convert to grayscale if color
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        h, w = gray.shape[:2]

        # 1. Blur Score: Variance of Laplacian (higher is sharper)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(laplacian.var())

        # 2. Noise Score: High frequency noise estimation via Gaussian residual
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise_diff = cv2.absdiff(gray, blurred)
        noise_score = float(np.mean(noise_diff))

        # 3. Contrast Score: Standard deviation of pixel intensities
        contrast_score = float(np.std(gray))

        # 4. Brightness Score: Mean pixel intensity (0 to 255)
        brightness_score = float(np.mean(gray))

        # 5. Estimated DPI based on standard A4 dimensions (8.27 x 11.69 inches)
        estimated_dpi_w = int(w / 8.27)
        estimated_dpi_h = int(h / 11.69)
        estimated_dpi = min(estimated_dpi_w, estimated_dpi_h)

        # 6. Readability Index (Normalized 0.0 to 1.0)
        # Scaled blur (max out at 800), contrast (target 50+), dpi (target 200+)
        norm_blur = min(1.0, max(0.0, blur_score / 600.0))
        norm_contrast = min(1.0, max(0.0, contrast_score / 60.0))
        norm_dpi = min(1.0, max(0.0, estimated_dpi / 200.0))
        norm_noise = max(0.0, 1.0 - (noise_score / 25.0))

        readability_index = round(
            (norm_blur * 0.35) + (norm_contrast * 0.25) + (norm_dpi * 0.30) + (norm_noise * 0.10),
            4
        )

        # Quality Classification
        if readability_index >= 0.80 and estimated_dpi >= 200:
            grade = QualityGrade.EXCELLENT
            rec_pipeline = "STANDARD_PASS_THROUGH"
        elif readability_index >= 0.65 and estimated_dpi >= 150:
            grade = QualityGrade.GOOD
            rec_pipeline = "STANDARD_WITH_LIGHT_CLAHE"
        elif readability_index >= 0.45:
            grade = QualityGrade.MODERATE
            rec_pipeline = "BICUBIC_UPSCALE_AND_ADAPTIVE_BINARIZATION"
        elif readability_index >= 0.25:
            grade = QualityGrade.POOR
            rec_pipeline = "MULTI_SCALE_SUPER_RESOLUTION_AND_COMB_FILTERING"
        else:
            grade = QualityGrade.SEVERELY_DEGRADED
            rec_pipeline = "HIGH_ENHANCEMENT_WITH_HITL_ESCALATION"

        return {
            "quality_grade": grade.value,
            "blur_score": round(blur_score, 2),
            "noise_score": round(noise_score, 2),
            "contrast_score": round(contrast_score, 2),
            "brightness_score": round(brightness_score, 2),
            "estimated_dpi": estimated_dpi,
            "readability_index": readability_index,
            "is_severely_degraded": grade in [QualityGrade.POOR, QualityGrade.SEVERELY_DEGRADED],
            "recommended_pipeline": rec_pipeline
        }
