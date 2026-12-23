"""
Universal AI Document Intelligence Platform — Orientation Resolver
Evaluates four orientation hypotheses (0°, 90°, 180°, 270°) by fusing Phase 4
geometric heuristics with OCR token recognition evidence and lexical sanity checks.
Resolves Phase 4's 180° ambiguity contract without silently forcing uncertain results.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from ocr.models import (
    OrientationHypothesis,
    OrientationResolutionResult,
    OCRWord,
    ConfidenceStatus,
)
from configs.logging_config import logger


class OrientationResolver:
    """
    Multi-hypothesis orientation adjudicator.
    Combines Phase 4 preliminary geometric energy with OCR token confidence,
    vowel distribution, printable character ratio, and text angle classifiers.
    """

    def __init__(
        self,
        ambiguity_margin: float = 0.15,
        min_verification_confidence: float = 0.50,
    ):
        self.ambiguity_margin = ambiguity_margin
        self.min_verification_confidence = min_verification_confidence

    def resolve(
        self,
        phase4_estimated_angle: int = 0,
        phase4_confidence: float = 0.50,
        phase4_requires_verification: bool = True,
        ocr_angle_prediction: Optional[Tuple[int, float]] = None,
        extracted_words: Optional[List[OCRWord]] = None,
        raw_text: Optional[str] = None,
    ) -> OrientationResolutionResult:
        """
        Adjudicate page orientation across 0°, 90°, 180°, and 270°.

        Args:
            phase4_estimated_angle: Angle from Phase 4 geometry heuristic (0, 90, 180, 270).
            phase4_confidence: Confidence score from Phase 4 (0.0..1.0).
            phase4_requires_verification: Whether Phase 4 flagged 180°/ambiguity requiring OCR.
            ocr_angle_prediction: Optional (angle, conf) from OCR engine angle classifier.
            extracted_words: Recognized OCR tokens for lexical analysis.
            raw_text: Extracted plain text string.

        Returns:
            OrientationResolutionResult with top angle, confidence, and all 4 hypotheses.
        """
        hypotheses_scores: Dict[int, float] = {0: 0.25, 90: 0.25, 180: 0.25, 270: 0.25}
        reasons: Dict[int, str] = {
            0: "Base prior",
            90: "Base prior",
            180: "Base prior",
            270: "Base prior",
        }

        # -------------------------------------------------------------
        # 1. Integrate Phase 4 Geometric Heuristic Prior
        # -------------------------------------------------------------
        if not phase4_requires_verification and phase4_confidence >= 0.80:
            # Strong geometric evidence (e.g. landscape 90° flip)
            hypotheses_scores[phase4_estimated_angle] += 0.40
            reasons[phase4_estimated_angle] = (
                f"Strong Phase 4 geometric prior (conf={phase4_confidence:.2f})"
            )
        else:
            # 180° ambiguity case: geometric energy is symmetric
            hypotheses_scores[phase4_estimated_angle] += 0.15
            reasons[phase4_estimated_angle] = (
                f"Phase 4 preliminary candidate (requires OCR verification)"
            )
            # Give equal initial weight to 180° inverse
            opposite_angle = (phase4_estimated_angle + 180) % 360
            hypotheses_scores[opposite_angle] += 0.10
            reasons[opposite_angle] = "180° symmetric inversion candidate"

        # -------------------------------------------------------------
        # 2. Integrate OCR Angle Classifier (if available from engine)
        # -------------------------------------------------------------
        has_ocr_evidence = False
        if ocr_angle_prediction is not None:
            pred_angle, pred_conf = ocr_angle_prediction
            if pred_angle in hypotheses_scores:
                hypotheses_scores[pred_angle] += (pred_conf * 0.60)
                reasons[pred_angle] = (
                    f"OCR text-angle classifier predicted {pred_angle}° (conf={pred_conf:.2f})"
                )
                has_ocr_evidence = True

        # -------------------------------------------------------------
        # 3. Evaluate Lexical / Linguistic OCR Token Evidence
        # -------------------------------------------------------------
        text_str = raw_text or ""
        if not text_str and extracted_words:
            text_str = " ".join(w.text for w in extracted_words if w.text)

        if text_str.strip():
            has_ocr_evidence = True
            vowels = set("aeiouAEIOU")
            total_alpha = sum(1 for c in text_str if c.isalpha())
            vowel_count = sum(1 for c in text_str if c in vowels)

            vowel_ratio = (vowel_count / total_alpha) if total_alpha > 0 else 0.0
            printable_ratio = sum(1 for c in text_str if c.isprintable()) / max(1, len(text_str))

            # Standard natural language text has vowel ratio between 20% and 60%
            is_lexically_sound = (0.20 <= vowel_ratio <= 0.60) and (printable_ratio > 0.85)

            if is_lexically_sound:
                # Text in the current orientation (0° as extracted) makes linguistic sense!
                hypotheses_scores[0] += 0.55
                reasons[0] += f" | Lexical coherence confirmed (vowel_ratio={vowel_ratio:.2f})"
                # Inverse 180° penalty
                hypotheses_scores[180] = max(0.01, hypotheses_scores[180] - 0.20)
                reasons[180] += " | Rejected: 0° text is linguistically coherent"
            else:
                # Extracted text is garbled / high consonant clusters -> possible upside-down 180°
                hypotheses_scores[180] += 0.20
                reasons[180] += f" | Low lexical coherence at 0° (vowel_ratio={vowel_ratio:.2f})"

        # -------------------------------------------------------------
        # 4. Normalize Scores & Form Hypotheses List
        # -------------------------------------------------------------
        total_score = sum(hypotheses_scores.values())
        if total_score > 0:
            for k in hypotheses_scores:
                hypotheses_scores[k] = round(hypotheses_scores[k] / total_score, 4)

        sorted_angles = sorted(
            hypotheses_scores.keys(),
            key=lambda a: hypotheses_scores[a],
            reverse=True,
        )

        top_angle = sorted_angles[0]
        top_score = hypotheses_scores[top_angle]
        second_angle = sorted_angles[1]
        second_score = hypotheses_scores[second_angle]

        # Check for ambiguity
        score_diff = top_score - second_score
        is_ambiguous = (score_diff < self.ambiguity_margin)

        # Verification complete only when sufficient OCR evidence resolved the ambiguity
        verification_complete = (
            has_ocr_evidence
            and not is_ambiguous
            and (top_score >= self.min_verification_confidence)
        )

        hypothesis_objects = [
            OrientationHypothesis(
                angle=ang,
                score=hypotheses_scores[ang],
                reason=reasons[ang],
            )
            for ang in sorted_angles
        ]

        logger.debug(
            "Orientation resolved: %d° (score=%.3f, ambiguous=%s, verified=%s)",
            top_angle, top_score, is_ambiguous, verification_complete,
        )

        return OrientationResolutionResult(
            resolved_angle=top_angle,
            confidence=round(top_score, 4),
            confidence_status=ConfidenceStatus.CALIBRATED if has_ocr_evidence else ConfidenceStatus.ESTIMATED,
            hypotheses=hypothesis_objects,
            is_ambiguous=is_ambiguous,
            verification_complete=verification_complete,
            source="ocr_orientation_resolver",
        )
