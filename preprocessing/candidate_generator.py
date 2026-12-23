"""
Universal AI Document Intelligence Platform — Multi-Candidate Image Optimization
Generates diverse preprocessing candidates (CLAHE, Otsu, Adaptive, Denoised, Sharpened, Color),
computes image quality metrics, and exposes an evaluation hook for Phase 5 OCR feedback.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np

from preprocessing.models import CandidateType, CandidateResult, ImageQualityMetrics
from preprocessing.quality_analyzer import AdvancedQualityAnalyzer
from preprocessing.adaptive_enhancer import AdaptiveEnhancer
from configs.logging_config import logger


class CandidateGenerator:
    """
    Produces multiple enhancement candidates for degraded or ambiguous documents.
    Maintains candidate artifacts and provides OCR evaluation ranking interfaces.
    """

    def __init__(
        self,
        quality_analyzer: Optional[AdvancedQualityAnalyzer] = None,
        enhancer: Optional[AdaptiveEnhancer] = None,
    ):
        self.quality_analyzer = quality_analyzer or AdvancedQualityAnalyzer()
        self.enhancer = enhancer or AdaptiveEnhancer()

    def generate_candidates(
        self,
        image_gray: np.ndarray,
        output_dir: Path,
        page_number: int = 1,
        image_bgr: Optional[np.ndarray] = None,
    ) -> List[CandidateResult]:
        """
        Generate candidates A through F (and G for color) and evaluate initial visual scores.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        results: List[CandidateResult] = []

        candidates_map: Dict[CandidateType, np.ndarray] = {}

        # Candidate A: Original Grayscale
        candidates_map[CandidateType.ORIGINAL_GRAY] = image_gray.copy()

        # Candidate B: CLAHE Enhancement
        candidates_map[CandidateType.CLAHE_ENHANCED] = self.enhancer.apply_clahe(image_gray)

        # Candidate C: Otsu Thresholding
        _, otsu = cv2.threshold(image_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates_map[CandidateType.OTSU_BINARIZED] = otsu

        # Candidate D: Adaptive Gaussian Thresholding
        adaptive = cv2.adaptiveThreshold(
            image_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 17, 4
        )
        candidates_map[CandidateType.ADAPTIVE_GAUSSIAN] = adaptive

        # Candidate E: Bilateral Denoising + CLAHE
        denoised = self.enhancer.denoise_gaussian(image_gray)
        candidates_map[CandidateType.DENOISED_CLAHE] = self.enhancer.apply_clahe(denoised)

        # Candidate F: Sharpening + Adaptive Thresholding
        sharpened = self.enhancer.conservative_sharpen(image_gray, strength=0.6)
        candidates_map[CandidateType.SHARPENED_ADAPTIVE] = cv2.adaptiveThreshold(
            sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3
        )

        # Candidate G (Optional): Color Enhanced
        if image_bgr is not None and len(image_bgr.shape) == 3 and image_bgr.shape[2] == 3:
            candidates_map[CandidateType.COLOR_ENHANCED] = self.enhancer.enhance_color_preserved(image_bgr)

        # Save and score each candidate
        for cand_type, img in candidates_map.items():
            filename = f"page_{page_number}_{cand_type.value}.png"
            file_path = output_dir / filename

            # Safe write with error check
            success = cv2.imwrite(str(file_path), img)
            if not success:
                logger.error("Failed to write candidate image to %s", file_path)
                continue

            metrics = self.quality_analyzer.analyze(img)

            # Heuristic suitability score prior to Phase 5 OCR feedback
            # Balance contrast, sharpness, and clean background
            suitability = self._compute_pre_ocr_suitability(cand_type, metrics)

            results.append(
                CandidateResult(
                    candidate_type=cand_type,
                    image_path=file_path,
                    quality_metrics=metrics,
                    ocr_suitability_score=round(suitability, 2),
                )
            )

        # Sort by suitability descending
        results.sort(key=lambda r: r.ocr_suitability_score, reverse=True)
        return results

    def _compute_pre_ocr_suitability(self, cand_type: CandidateType, metrics: ImageQualityMetrics) -> float:
        """
        Calculates heuristic OCR suitability prior to direct OCR engine feedback.
        """
        score = metrics.composite_score

        # Boost CLAHE and Denoised CLAHE slightly for general OCR robustness
        if cand_type in (CandidateType.DENOISED_CLAHE, CandidateType.CLAHE_ENHANCED):
            score += 5.0
        # Check binarization dark pixel ratio (penalize completely washed out or over-inked)
        if cand_type in (CandidateType.OTSU_BINARIZED, CandidateType.ADAPTIVE_GAUSSIAN, CandidateType.SHARPENED_ADAPTIVE):
            if metrics.shadow_clipping_pct > 40.0 or metrics.shadow_clipping_pct < 2.0:
                score -= 15.0

        return max(0.0, min(100.0, score))

    def select_best_with_ocr_feedback(
        self,
        candidate_results: List[CandidateResult],
        ocr_feedback_map: Dict[CandidateType, Dict[str, Any]],
    ) -> CandidateResult:
        """
        Interface for Phase 5 to update candidates with empirical OCR recognition confidence.
        ocr_feedback_map: { CandidateType: {"confidence": float, "cer": float, "char_count": int} }
        """
        if not candidate_results:
            raise ValueError("Candidate results list is empty")

        best_cand = candidate_results[0]
        best_combined_score = -1.0

        for cand in candidate_results:
            feedback = ocr_feedback_map.get(cand.candidate_type)
            if feedback:
                cand.phase5_ocr_feedback = feedback
                ocr_conf = feedback.get("confidence", 0.0)  # 0.0 to 1.0
                char_count = feedback.get("char_count", 0)

                # Combined score: 70% OCR engine confidence + 30% image quality
                combined = (ocr_conf * 70.0) + (cand.quality_metrics.composite_score * 0.30)
                if char_count == 0:
                    combined -= 40.0
                if combined > best_combined_score:
                    best_combined_score = combined
                    best_cand = cand

        logger.info(
            "Selected optimal preprocessing candidate via OCR feedback: %s (Score: %.2f)",
            best_cand.candidate_type.value,
            best_combined_score,
        )
        return best_cand
