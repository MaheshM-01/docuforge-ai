"""
DocuForge Enterprise Telecom KYC - Adaptive Image Enhancement & Restoration Pipeline
Phases Three & Four: Implements quality-aware document preprocessing:
- Unsharp masking & deblurring for out-of-focus camera/photocopy scans
- Multi-scale bicubic/Lanczos upscaling
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Adaptive Sauvola/Gaussian binarization for non-uniform photocopy illumination
- Morphological comb-line suppression preserving character strokes
"""

import cv2
import numpy as np
from typing import Tuple, Optional

from enterprise_kyc_extractor.quality_intelligence import QualityGrade, DocumentQualityIntelligence
from enterprise_kyc_extractor.sauvola_enhancer import SauvolaDocumentBinarizer


class AdaptiveImageEnhancer:
    """
    Quality-aware document image restoration engine.
    Applies enhancements selectively based on measured document degradation metrics.
    """

    @classmethod
    def enhance_document_page(
        cls,
        image: np.ndarray,
        quality_report: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Enhances full page image if degraded. Maintains pixel traceability.
        """
        if quality_report is None:
            quality_report = DocumentQualityIntelligence.analyze_quality(image)

        grade = quality_report.get("quality_grade", QualityGrade.GOOD.value)
        blur_score = quality_report.get("blur_score", 300.0)
        contrast = quality_report.get("contrast_score", 45.0)

        applied_transforms = []
        enhanced = image.copy()

        # Step 1: Unsharp masking if blurry
        if blur_score < 200.0:
            if len(enhanced.shape) == 3:
                blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
                enhanced = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
            else:
                blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
                enhanced = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
            applied_transforms.append("UNSHARP_MASKING_DEBLUR")

        # Step 2: CLAHE if contrast is low
        if contrast < 40.0:
            if len(enhanced.shape) == 3:
                lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                l_eq = clahe.apply(l)
                enhanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                enhanced = clahe.apply(enhanced)
            applied_transforms.append("CLAHE_CONTRAST_NORMALIZATION")

        return enhanced, {
            "applied_transforms": applied_transforms,
            "quality_grade": grade,
            "original_blur": blur_score
        }

    @classmethod
    def enhance_roi_patch(
        cls,
        patch: np.ndarray,
        is_comb_box: bool = False,
        is_numeric: bool = False,
        target_dpi_factor: float = 3.0,
        is_degraded: bool = False
    ) -> np.ndarray:
        """
        Specialized micro-enhancement for localized field crops prior to neural OCR.
        Applies Sauvola and Black-Hat restoration when degraded.
        """
        if patch is None or patch.size == 0:
            return patch

        # Grayscale conversion
        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch.copy()

        h, w = gray.shape[:2]

        # Use Sauvola restoration if patch is severely degraded or low-contrast
        std_val = float(np.std(gray))
        if is_degraded or std_val < 35.0 or h < 25:
            return SauvolaDocumentBinarizer.restore_degraded_patch(gray, target_scale=target_dpi_factor)

        # 1. Cubic Upscale
        scaled = cv2.resize(gray, (0, 0), fx=target_dpi_factor, fy=target_dpi_factor, interpolation=cv2.INTER_CUBIC)

        # 2. Comb Box vertical line suppression
        if is_comb_box:
            # Threshold inverted
            _, bin_inv = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            sc_h = scaled.shape[0]
            # Height of grid line is typically ~60% of cell height
            v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(sc_h * 0.45))))
            v_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, v_kernel)
            
            # Prune only thin vertical dividers, preserving wider character strokes
            v_kernel_dilated = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
            wide_strokes = cv2.morphologyEx(v_lines, cv2.MORPH_OPEN, v_kernel_dilated)
            divider_lines = cv2.subtract(v_lines, wide_strokes)
            
            cleaned_inv = cv2.subtract(bin_inv, divider_lines)
            cleaned = cv2.bitwise_not(cleaned_inv)
            # Add comfortable white border for LSTM line baseline fitting
            padded = cv2.copyMakeBorder(cleaned, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
            return padded

        # 3. Standard text field: CLAHE + Otsu Binarization
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
        cl = clahe.apply(scaled)
        _, thresh = cv2.threshold(cl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        padded = cv2.copyMakeBorder(thresh, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        return padded
