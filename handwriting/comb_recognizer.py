"""
DocuForge AI — Constrained Comb-Box Character Recognizer (Phase 14)
Processes boxed alphanumeric fields (Aadhaar, PAN, Mobile, DOB, Names) on structured forms.
Cleans comb borders, performs lexicon-aware character disambiguation, and enforces zero-hallucination.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from handwriting.models import (
    HandwrittenCharacterCell,
    HandwrittenFieldResult,
    HandwritingType,
    StrokeQuality
)
from ocr.rapid_engine import RapidOCREngine


# Lexicon Disambiguation Tables
DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"
}

LETTER_TO_DIGIT = {
    "O": "0", "o": "0", "D": "0", "Q": "0",
    "I": "1", "l": "1", "i": "1", "|": "1",
    "Z": "2", "z": "2",
    "A": "4",
    "S": "5", "s": "5",
    "G": "6", "b": "6",
    "B": "8",
    "g": "9", "q": "9"
}


class CombCharacterRecognizer:
    """
    Recognizes individual handwritten block-characters inside segmented comb cells.
    Applies mathematical morphological cleaning, border isolation, and syntactic lexicon masking.
    """

    def __init__(
        self,
        ocr_engine: Optional[RapidOCREngine] = None,
        enable_single_cell_crnn: bool = False,
    ):
        self.ocr_engine = ocr_engine or RapidOCREngine()
        self.enable_single_cell_crnn = bool(enable_single_cell_crnn)

    @staticmethod
    def disambiguate_character(char: str, expected_charset: str = "ALPHANUMERIC") -> str:
        """Disambiguates visually confusing characters according to syntactic lexical context."""
        if not char:
            return ""
        if expected_charset == "NUMERIC":
            return LETTER_TO_DIGIT.get(char, LETTER_TO_DIGIT.get(char.upper(), char.upper()))
        elif expected_charset == "ALPHABETIC":
            return DIGIT_TO_LETTER.get(char, DIGIT_TO_LETTER.get(char.upper(), char.upper()))
        return char.upper()

    @staticmethod
    def clean_cell_borders(cell_img: np.ndarray) -> np.ndarray:
        """
        Removes comb box borders and grid artifacts to prevent boundary lines
        from masquerading as vertical strokes (such as '1' or 'I').
        """
        if cell_img is None or cell_img.size == 0:
            return cell_img

        h, w = cell_img.shape[:2]
        pad_y = max(1, int(h * 0.12))
        pad_x = max(1, int(w * 0.12))

        # Crop out outer 12% margin containing box borders
        cropped = cell_img[pad_y:h - pad_y, pad_x:w - pad_x]
        if cropped.size == 0:
            return cell_img

        # Re-pad with white background to maintain original spatial dimension
        cleaned = cv2.copyMakeBorder(
            cropped, pad_y, pad_y, pad_x, pad_x,
            cv2.BORDER_CONSTANT, value=[255, 255, 255] if len(cell_img.shape) == 3 else 255
        )
        return cleaned

    def recognize_single_cell(
        self,
        cell_img: np.ndarray,
        cell_index: int,
        expected_charset: str = "ALPHANUMERIC",
        bbox: Optional[Dict[str, float]] = None
    ) -> HandwrittenCharacterCell:
        """
        Transcribes a single isolated comb box cell crop.
        """
        if cell_img is None or cell_img.size == 0:
            return HandwrittenCharacterCell(
                cell_index=cell_index,
                character=None,
                confidence=0.0,
                is_empty=True,
                stroke_quality=StrokeQuality.ILLEGIBLE,
                bbox=bbox or {}
            )

        h, w = cell_img.shape[:2]

        # 1. Clean outer borders BEFORE measuring interior ink so empty box grid lines
        # do not trigger Otsu false positives or [ILLEGIBLE] '?' detections.
        cleaned_cell = self.clean_cell_borders(cell_img)
        gray = cv2.cvtColor(cleaned_cell, cv2.COLOR_BGR2GRAY) if len(cleaned_cell.shape) == 3 else cleaned_cell.copy()

        # Genuine dark-ink contrast guard: blank/bright white cells lack foreground ink
        p2, p98 = np.percentile(gray, [2, 98])
        if float(gray.min()) >= 205 and (float(p98) - float(p2)) < 35.0:
            return HandwrittenCharacterCell(
                cell_index=cell_index,
                character=None,
                confidence=1.0,
                is_empty=True,
                stroke_quality=StrokeQuality.CLEAR,
                bbox=bbox or {}
            )

        # Measure true dark ink density (bounded below gray < 195)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark_mask = (bin_inv > 0) & (gray < 195)
        ink_ratio = float(np.sum(dark_mask)) / float(h * w)

        # 2. Zero-Ink Empty Cell Guard
        if ink_ratio < 0.015:
            return HandwrittenCharacterCell(
                cell_index=cell_index,
                character=None,
                confidence=1.0,
                is_empty=True,
                stroke_quality=StrokeQuality.CLEAR,
                bbox=bbox or {}
            )

        # Stage 3D: CH/EN CTC single-cell recognition on 64x64 isolated cells emits
        # severe CJK mojibake; bypass it by default while preserving ink/empty cell state.
        if not self.enable_single_cell_crnn:
            return HandwrittenCharacterCell(
                cell_index=cell_index,
                character=None,
                confidence=0.0,
                is_empty=False,
                stroke_quality=StrokeQuality.ILLEGIBLE,
                bbox=bbox or {}
            )

        # Resize to standard OCR input dimension with white padding
        target_dim = 64
        cell_resized = cv2.resize(cleaned_cell, (target_dim, target_dim), interpolation=cv2.INTER_CUBIC)

        # 3. Neural OCR Glyph Recognition via Fast CRNN Text Recognizer
        raw_char = None
        conf = 0.50

        try:
            engine = self.ocr_engine._get_engine()
            if hasattr(engine, "text_recognizer") and engine.text_recognizer:
                rec_res, _ = engine.text_recognizer([cell_resized])
                if rec_res and rec_res[0]:
                    cand_text, c_conf = rec_res[0]
                    if cand_text and cand_text.strip():
                        raw_char = cand_text.strip()[0]
                        conf = float(c_conf) if float(c_conf) > 1e-4 else 0.75
        except Exception:
            pass

        if not raw_char:
            ocr_res = self.ocr_engine.extract_text(cell_resized)
            if ocr_res.lines:
                cand_text = ocr_res.lines[0].text.strip()
                if cand_text:
                    raw_char = cand_text[0]
                    conf = ocr_res.lines[0].confidence or 0.75

        # If OCR did not detect a clear line, check if stroke exists
        if not raw_char:
            if ink_ratio > 0.05:
                # Ambiguous or faint stroke present but unreadable
                return HandwrittenCharacterCell(
                    cell_index=cell_index,
                    character=None,
                    confidence=0.30,
                    is_empty=False,
                    stroke_quality=StrokeQuality.ILLEGIBLE,
                    bbox=bbox or {}
                )
            else:
                return HandwrittenCharacterCell(
                    cell_index=cell_index,
                    character=None,
                    confidence=0.90,
                    is_empty=True,
                    stroke_quality=StrokeQuality.CLEAR,
                    bbox=bbox or {}
                )

        # 4. Lexicon-Aware Disambiguation
        char_upper = raw_char.upper()
        if expected_charset == "NUMERIC":
            final_char = LETTER_TO_DIGIT.get(char_upper, char_upper)
            if not final_char.isdigit():
                # Non-digit in strictly numeric field -> Low confidence
                conf = max(0.20, conf - 0.35)
        elif expected_charset == "ALPHABETIC":
            final_char = DIGIT_TO_LETTER.get(char_upper, char_upper)
            if not final_char.isalpha():
                conf = max(0.20, conf - 0.35)
        else:
            final_char = char_upper

        stroke_q = StrokeQuality.CLEAR if conf >= 0.70 else StrokeQuality.FAINT

        return HandwrittenCharacterCell(
            cell_index=cell_index,
            character=final_char,
            confidence=round(conf, 4),
            is_empty=False,
            stroke_quality=stroke_q,
            bbox=bbox or {}
        )

    # Alias for convenience
    recognize_cell = recognize_single_cell

    def recognize_comb_field(
        self,
        cell_crops: List[np.ndarray],
        field_name: str,
        expected_charset: str = "ALPHANUMERIC",
        field_bbox: Optional[Dict[str, float]] = None
    ) -> HandwrittenFieldResult:
        """
        Transcribes a sequential series of comb cells into a coherent field string.
        """
        recognized_cells: List[HandwrittenCharacterCell] = []
        chars: List[str] = []
        confidences: List[float] = []
        has_illegible = False

        for idx, crop in enumerate(cell_crops):
            cell_res = self.recognize_single_cell(
                crop,
                cell_index=idx,
                expected_charset=expected_charset
            )
            recognized_cells.append(cell_res)

            if not cell_res.is_empty:
                if cell_res.character:
                    chars.append(cell_res.character)
                    confidences.append(cell_res.confidence)
                else:
                    chars.append("?")
                    confidences.append(cell_res.confidence)
                    has_illegible = True

        full_text = "".join(chars).strip() if chars else None
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        stroke_q = StrokeQuality.CLEAR
        if has_illegible or "?" in (full_text or ""):
            stroke_q = StrokeQuality.ILLEGIBLE
        elif avg_conf < 0.70:
            stroke_q = StrokeQuality.FAINT

        return HandwrittenFieldResult(
            field_name=field_name,
            recognized_text=full_text,
            confidence=round(avg_conf, 4),
            is_handwritten=True,
            handwriting_type=HandwritingType.COMB_BOX,
            stroke_quality=stroke_q,
            cell_confidences=confidences,
            bbox=field_bbox or {},
            is_legible=(stroke_q != StrokeQuality.ILLEGIBLE),
            error_message=(
                "single_cell_64x64_crnn_bypassed"
                if (not self.enable_single_cell_crnn and has_illegible)
                else None
            ),
        )
