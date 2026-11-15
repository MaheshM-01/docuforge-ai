"""
DocuForge Enterprise Telecom KYC - Sauvola & Advanced Document Binarization Subsystem
Implements Sauvola adaptive thresholding and morphological Black-Hat filtering
specifically engineered for degraded, low-resolution, and photocopy documents.
"""

import cv2
import numpy as np


class SauvolaDocumentBinarizer:
    """
    High-performance Sauvola and Black-Hat binarizer for severely degraded documents.
    Effectively separates ink strokes from photocopy background noise and JPEG artifacts.
    """

    @classmethod
    def sauvola_threshold(
        cls,
        gray: np.ndarray,
        window_size: int = 25,
        k: float = 0.2,
        r: float = 128.0
    ) -> np.ndarray:
        """
        Applies Sauvola adaptive thresholding:
        T(x,y) = m(x,y) * (1 + k * (s(x,y) / r - 1))
        where m is local mean and s is local standard deviation.
        """
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        # Ensure odd window size
        if window_size % 2 == 0:
            window_size += 1

        gray_float = gray.astype(np.float32)
        mean = cv2.boxFilter(gray_float, cv2.CV_32F, (window_size, window_size))
        sq_mean = cv2.boxFilter(gray_float ** 2, cv2.CV_32F, (window_size, window_size))
        variance = sq_mean - (mean ** 2)
        variance = np.maximum(variance, 0)
        std = np.sqrt(variance)

        threshold = mean * (1.0 + k * ((std / r) - 1.0))
        binary = np.where(gray_float > threshold, 255, 0).astype(np.uint8)
        return binary

    @classmethod
    def blackhat_enhance(
        cls,
        gray: np.ndarray,
        kernel_size: int = 15
    ) -> np.ndarray:
        """
        Isolates dark ink strokes on light backgrounds, removing uneven illumination and photocopy gradient.
        BlackHat = Closing(I) - I
        """
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        # Bilateral filter to smooth flat noise while preserving edges
        denoised = cv2.bilateralFilter(gray, 5, 50, 50)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, kernel)
        norm_bh = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
        return norm_bh

    @classmethod
    def restore_degraded_patch(
        cls,
        patch: np.ndarray,
        target_scale: float = 4.0
    ) -> np.ndarray:
        """
        Complete restoration pipeline: Bilateral Denoising -> Black-Hat Isolation -> Lanczos Upscaling -> Sauvola.
        """
        if patch is None or patch.size == 0:
            return patch

        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch.copy()

        # Step 1: Black-Hat ink isolation
        bh = cls.blackhat_enhance(gray, kernel_size=11)

        # Step 2: High-fidelity Lanczos-4 upscaling
        scaled = cv2.resize(bh, (0, 0), fx=target_scale, fy=target_scale, interpolation=cv2.INTER_LANCZOS4)

        # Step 3: Invert so text is dark on white background
        inverted = 255 - scaled

        # Step 4: Sauvola binarization
        binarized = cls.sauvola_threshold(inverted, window_size=21, k=0.15)
        
        # Step 5: Add comfortable whitespace border for LSTM baseline fitting
        padded = cv2.copyMakeBorder(binarized, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        return padded
