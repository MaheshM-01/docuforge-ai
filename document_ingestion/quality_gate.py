"""
Universal AI Document Intelligence Platform — Quality Gate Subsystem
Implements Laplacian variance blur detection, resolution auditing, image quality scoring,
and auto-enhancement recovery retry pipelines.
"""

from pathlib import Path
from typing import Union, Tuple, List, Optional
import cv2
import numpy as np
from PIL import Image

from configs.settings import settings
from configs.logging_config import logger
from document_ingestion.models import QualityVerdict, ImageQualityAssessment


class QualityGateEngine:
    def __init__(
        self,
        blur_threshold: Optional[float] = None,
        retry_threshold: Optional[float] = None,
        min_dpi: Optional[int] = None
    ):
        self.blur_threshold = blur_threshold or settings.BLUR_LAPLACIAN_THRESHOLD
        self.retry_threshold = retry_threshold or settings.BLUR_RETRY_THRESHOLD
        self.min_dpi = min_dpi or settings.MIN_RESOLUTION_DPI

    @staticmethod
    def load_image_as_numpy(image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """Converts diverse image formats into a standard BGR numpy array."""
        if isinstance(image_input, np.ndarray):
            return image_input
        elif isinstance(image_input, (str, Path)):
            p = str(image_input)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Failed to read image from path: {p}")
            return img
        elif isinstance(image_input, Image.Image):
            rgb = np.array(image_input)
            if len(rgb.shape) == 2:
                return cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
            elif rgb.shape[2] == 4:
                return cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

    @staticmethod
    def calculate_laplacian_blur(image_bgr: np.ndarray) -> float:
        """
        Computes the Focus Measure using the Variance of Laplacian (Pech-Pacheco et al.).
        Higher values indicate sharp edges; low values signify optical or motion blur.
        """
        if len(image_bgr.shape) == 3:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_bgr
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = float(laplacian.var())
        return round(variance, 2)

    @staticmethod
    def calculate_contrast(image_bgr: np.ndarray) -> float:
        """Computes Root Mean Square (RMS) contrast of luminance."""
        if len(image_bgr.shape) == 3:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_bgr
        std_dev = float(gray.std())
        # Normalize to 0..100
        norm_contrast = round(min(100.0, (std_dev / 128.0) * 100.0), 2)
        return norm_contrast

    @staticmethod
    def calculate_brightness(image_bgr: np.ndarray) -> float:
        """Calculates average image luminance (0..255)."""
        if len(image_bgr.shape) == 3:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_bgr
        return round(float(gray.mean()), 2)

    @staticmethod
    def auto_enhance_image(image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Applies unsharp masking and CLAHE contrast enhancement to recover moderately blurred scans.
        Returns the enhanced image and its new Laplacian variance.
        """
        # 1. Unsharp mask for high-frequency edge sharpening
        gaussian = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=2.0)
        sharpened = cv2.addWeighted(image_bgr, 1.5, gaussian, -0.5, 0)

        # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization) on Luminance channel
        lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced_lab = cv2.merge((cl, a, b))
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        new_variance = QualityGateEngine.calculate_laplacian_blur(enhanced_bgr)
        return enhanced_bgr, new_variance

    def assess_quality(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        estimated_dpi: int = 300
    ) -> ImageQualityAssessment:
        """
        Comprehensive multi-factor image quality audit.
        Evaluates blur, contrast, brightness, and resolution, and assigns routing verdict.
        """
        img = self.load_image_as_numpy(image_input)
        h, w = img.shape[:2]

        laplacian_var = self.calculate_laplacian_blur(img)
        contrast = self.calculate_contrast(img)
        brightness = self.calculate_brightness(img)

        diagnostics: List[str] = []
        is_blurry = laplacian_var < self.blur_threshold

        # 1. Evaluate Blur & Sharpness
        if laplacian_var >= self.blur_threshold:
            diagnostics.append(f"Image sharpness excellent (Laplacian Var: {laplacian_var:.1f} >= {self.blur_threshold})")
        elif laplacian_var >= self.retry_threshold:
            diagnostics.append(f"Moderate blur detected (Laplacian Var: {laplacian_var:.1f}). Eligible for enhancement retry.")
        else:
            diagnostics.append(f"Critical blur detected (Laplacian Var: {laplacian_var:.1f} < {self.retry_threshold}). Unreadable text.")

        # 2. Evaluate Exposure & Lighting
        if brightness < 40.0:
            diagnostics.append(f"Severe underexposure / dark image (Brightness: {brightness:.1f})")
        elif brightness > 235.0:
            diagnostics.append(f"Severe overexposure / washed out image (Brightness: {brightness:.1f})")

        # 3. Evaluate Contrast
        if contrast < 25.0:
            diagnostics.append(f"Low dynamic contrast (RMS: {contrast:.1f})")

        # 4. Evaluate Resolution & DPI
        if estimated_dpi < self.min_dpi:
            diagnostics.append(f"Low resolution ({w}x{h}, DPI: {estimated_dpi} < {self.min_dpi})")

        # 5. Compute Composite Quality Score (0..100)
        # Blur contributes 50%, contrast 25%, brightness balance 15%, resolution 10%
        blur_factor = min(1.0, laplacian_var / max(1.0, self.blur_threshold))
        contrast_factor = min(1.0, contrast / 50.0)
        brightness_factor = 1.0 - (abs(brightness - 128.0) / 128.0)
        res_factor = min(1.0, estimated_dpi / 300.0)

        composite = (
            (blur_factor * 50.0) +
            (contrast_factor * 25.0) +
            (brightness_factor * 15.0) +
            (res_factor * 10.0)
        )
        composite = round(max(0.0, min(100.0, composite)), 2)

        # 6. Assign Decision Verdict
        if laplacian_var >= self.blur_threshold and composite >= 65.0:
            verdict = QualityVerdict.PROCEED
        elif laplacian_var >= self.retry_threshold and composite >= 40.0:
            verdict = QualityVerdict.AUTO_ENHANCE_RETRY
        elif composite >= 30.0:
            verdict = QualityVerdict.ESCALATE_MANUAL_REVIEW
        else:
            verdict = QualityVerdict.REQUEST_REUPLOAD

        logger.debug(f"Quality Assessment: Var={laplacian_var}, Composite={composite}, Verdict={verdict.value}")

        return ImageQualityAssessment(
            laplacian_variance=laplacian_var,
            is_blurry=is_blurry,
            contrast_score=contrast,
            brightness_score=brightness,
            resolution_dpi=estimated_dpi,
            width_pixels=w,
            height_pixels=h,
            composite_quality_score=composite,
            verdict=verdict,
            diagnostics=diagnostics
        )
