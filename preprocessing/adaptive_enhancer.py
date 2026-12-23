"""
Universal AI Document Intelligence Platform — Adaptive Enhancement Engine
Provides illumination normalization, CLAHE contrast adaptation, conservative sharpening,
bilateral & median denoising, dedicated handwriting preservation, and color-preserving enhancement.
"""

from typing import Tuple, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessingProfile, ImageColorMode
from configs.logging_config import logger


class AdaptiveEnhancer:
    """
    Precision image enhancer with specialized modes for printed text,
    handwriting preservation, and color stamp/signature preservation.
    """

    def __init__(
        self,
        clahe_clip_limit: float = 2.5,
        clahe_tile_grid_size: int = 8,
        sharpen_strength: float = 0.5,
    ):
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.sharpen_strength = sharpen_strength

    def normalize_illumination(self, gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
        """
        Removes uneven lighting, shadows, and page gradients via morphological division.
        Calculates background approximation using large-radius morphological closing.
        """
        if gray is None or gray.size == 0:
            return gray

        # Kernel must be odd and sufficiently large to span across text lines
        k_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))

        # Background estimate
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

        # Normalize via division: I_norm = (I / background) * 255
        norm = cv2.divide(gray, background, scale=255)
        return norm

    def apply_clahe(
        self,
        image_gray: np.ndarray,
        clip_limit: Optional[float] = None,
        grid_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization.
        """
        clip = clip_limit or self.clahe_clip_limit
        grid = grid_size or self.clahe_tile_grid_size

        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        return clahe.apply(image_gray)

    def conservative_sharpen(self, image: np.ndarray, strength: Optional[float] = None) -> np.ndarray:
        """
        Enhances edge sharpness without halo artifacts using an unsharp mask.
        Formula: sharpened = image + strength * (image - gaussian_blur(image))
        """
        str_val = strength or self.sharpen_strength
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        unsharp = cv2.addWeighted(image, 1.0 + str_val, gaussian, -str_val, 0)
        return unsharp

    def denoise_gaussian(self, gray: np.ndarray) -> np.ndarray:
        """Edge-preserving bilateral filter for Gaussian noise suppression."""
        return cv2.bilateralFilter(gray, d=7, sigmaColor=40, sigmaSpace=40)

    def denoise_impulse(self, gray: np.ndarray) -> np.ndarray:
        """Median filter for salt-and-pepper / impulse noise."""
        return cv2.medianBlur(gray, 3)

    def enhance_color_preserved(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Color document enhancement:
        Converts BGR -> CIE LAB color space.
        Applies illumination normalization and CLAHE strictly to the Luminance (L) channel.
        Keeps Chrominance (A, B) channels pristine, preserving colored rubber stamps,
        blue/red ballpoint ink, and colored form borders.
        """
        if bgr_image is None or bgr_image.size == 0 or len(bgr_image.shape) < 3:
            return bgr_image

        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Enhance luminance
        l_norm = self.normalize_illumination(l_channel, kernel_size=41)
        l_enhanced = self.apply_clahe(l_norm, clip_limit=2.0, grid_size=8)

        # Merge back with untouched color channels
        merged_lab = cv2.merge([l_enhanced, a_channel, b_channel])
        enhanced_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
        return enhanced_bgr

    def enhance_handwriting_preservation(self, gray: np.ndarray) -> np.ndarray:
        """
        Handwriting preservation mode:
        1. Large-kernel illumination leveling (keeps faint pencil/pen strokes).
        2. Gentle bilateral filter (smooths paper grain without eroding stroke edges).
        3. Mild CLAHE contrast stretch.
        4. Soft local adaptive thresholding with gentle bias (prevents character thinning).
        """
        # Step 1: Background leveling
        leveled = self.normalize_illumination(gray, kernel_size=55)

        # Step 2: Gentle bilateral denoise (d=5, lower sigma)
        denoised = cv2.bilateralFilter(leveled, d=5, sigmaColor=25, sigmaSpace=25)

        # Step 3: Gentle CLAHE
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        contrast_boosted = clahe.apply(denoised)

        # Step 4: Soft adaptive binarization with large block size
        # Using block size 21 and small C=3 preserves thin handwriting loops
        soft_bin = cv2.adaptiveThreshold(
            contrast_boosted,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=3,
        )

        return soft_bin

    def binarize_adaptive(self, gray: np.ndarray) -> np.ndarray:
        """
        Standard document binarization with Otsu vs Gaussian adaptive triage.
        """
        # Test Otsu first
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_ratio = np.count_nonzero(otsu == 0) / float(otsu.size)

        # If dark pixel ratio is typical for printed documents (3% to 35%)
        if 0.03 <= dark_ratio <= 0.35:
            return otsu

        # Otherwise fallback to adaptive thresholding
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=4,
        )
        return adaptive
