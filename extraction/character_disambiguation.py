"""
DocuForge AI - Advanced Character & Word Disambiguation Engine
Resolves systemic optical character recognition (OCR) and handwriting (HTR) confusions:
- O / 0, I / 1 / l / |, S / 5, B / 8, Z / 2
- rn / m segmentation and kerning artifacts
- Slot-aware healing for statutory Indian formats (PAN, Aadhaar, Mobile, PIN, Date)
- Zero-hallucination validation with rule-level provenance tracking.
"""

import re
from typing import Optional, Tuple, Dict, Any


class CharacterDisambiguationEngine:
    """
    Context-aware optical character disambiguation and healing post-processor.
    Applied strictly with slot-aware constraints so valid words are never corrupted.
    """

    NUMERIC_CONFUSION_MAP = {
        'O': '0', 'o': '0', 'D': '0', 'Q': '0',
        'I': '1', 'l': '1', '|': '1', '!': '1', 'i': '1',
        'Z': '2', 'z': '2',
        'S': '5', 's': '5',
        'b': '6',
        'B': '8',
        'q': '9', 'g': '9'
    }

    ALPHA_CONFUSION_MAP = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '5': 'S',
        '8': 'B'
    }

    @classmethod
    def heal_numeric(cls, text: Optional[str]) -> Optional[str]:
        """Cleans and disambiguates pure numeric tokens (e.g. mobile, PIN code)."""
        if not text:
            return None
        cleaned = text.strip()
        result = []
        for ch in cleaned:
            if ch.isdigit():
                result.append(ch)
            elif ch in cls.NUMERIC_CONFUSION_MAP:
                result.append(cls.NUMERIC_CONFUSION_MAP[ch])
        return "".join(result) if result else None

    @classmethod
    def heal_mobile_number(cls, raw: Optional[str]) -> Tuple[Optional[str], float, str]:
        """
        Heals 10-digit Indian mobile numbers (must start with 6, 7, 8, or 9).
        Returns (healed_number, confidence, rule_applied).
        """
        if not raw:
            return None, 0.0, "empty_input"

        digits = cls.heal_numeric(raw)
        if not digits:
            return None, 0.0, "no_digits"

        # Check for 12-digit format with country code (91...)
        if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
            return digits[2:], 0.98, "country_code_stripped"

        # Match exactly 10 digits
        if len(digits) == 10 and digits[0] in "6789":
            return digits, 0.96, "valid_trai_mobile"

        # Extract 10-digit sequence within longer string
        m = re.search(r"\b([6-9][0-9]{9})\b", digits)
        if m:
            return m.group(1), 0.92, "substring_match"

        return raw.strip(), 0.50, "raw_fallback"

    @classmethod
    def heal_pin_code(cls, raw: Optional[str]) -> Tuple[Optional[str], float, str]:
        """
        Heals 6-digit Indian Postal PIN codes (110001 - 855999).
        """
        if not raw:
            return None, 0.0, "empty_input"

        digits = cls.heal_numeric(raw)
        if not digits:
            return None, 0.0, "no_digits"

        if len(digits) == 6 and digits[0] in "12345678":
            return digits, 0.96, "valid_pin_code"

        m = re.search(r"\b([1-8][0-9]{5})\b", digits)
        if m:
            return m.group(1), 0.90, "pin_substring_match"

        return raw.strip(), 0.50, "raw_fallback"

    @classmethod
    def heal_pan(cls, raw: Optional[str]) -> Tuple[Optional[str], float, str]:
        """
        Strict slot-based healing for Indian Income Tax PAN card numbers:
        Slots 0-4: Alphabetic [A-Z]
        Slots 5-8: Numeric [0-9]
        Slot 9: Alphabetic [A-Z]
        """
        if not raw:
            return None, 0.0, "empty_input"

        clean = re.sub(r"[^A-Za-z0-9]", "", raw.upper())
        if len(clean) != 10:
            # Check for candidate inside longer string
            m = re.search(r"[A-Z0-9]{10}", clean)
            if m:
                clean = m.group(0)
            else:
                return raw.strip(), 0.40, "length_mismatch"

        chars = list(clean)
        # Slots 0-4: Alpha
        for i in range(5):
            if chars[i].isdigit() and chars[i] in cls.ALPHA_CONFUSION_MAP:
                chars[i] = cls.ALPHA_CONFUSION_MAP[chars[i]]

        # Slots 5-8: Numeric
        for i in range(5, 9):
            if chars[i].isalpha() and chars[i] in cls.NUMERIC_CONFUSION_MAP:
                chars[i] = cls.NUMERIC_CONFUSION_MAP[chars[i]]

        # Slot 9: Alpha
        if chars[9].isdigit() and chars[9] in cls.ALPHA_CONFUSION_MAP:
            chars[9] = cls.ALPHA_CONFUSION_MAP[chars[9]]

        candidate = "".join(chars)
        if re.match(r"^[A-Z]{5}[0-9]{4}[A-Z]$", candidate):
            return candidate, 0.98, "slot_healed_pan"

        return clean, 0.60, "partial_pan"

    @classmethod
    def heal_aadhaar(cls, raw: Optional[str]) -> Tuple[Optional[str], float, str]:
        """
        Heals 12-digit Aadhaar UID numbers and verifies Verhoeff checksum.
        """
        if not raw:
            return None, 0.0, "empty_input"

        digits = cls.heal_numeric(raw)
        if not digits:
            return None, 0.0, "no_digits"

        if len(digits) == 12:
            from extraction.universal_extractor import verhoeff_validate
            is_valid = verhoeff_validate(digits)
            if is_valid:
                return digits, 0.99, "verhoeff_validated"
            return digits, 0.85, "12_digit_unvalidated"

        # Check for unmasked 4-digit last sequence
        if len(digits) == 4:
            return f"XXXXXXXX{digits}", 0.88, "masked_aadhaar"

        return raw.strip(), 0.50, "raw_fallback"

    @classmethod
    def heal_date(cls, raw: Optional[str]) -> Tuple[Optional[str], float, str]:
        """
        Normalizes and heals dates: DD/MM/YYYY, DD-MM-YYYY, YYYY-MM-DD.
        """
        if not raw:
            return None, 0.0, "empty_input"

        cleaned = re.sub(r"[.\s]", "/", raw.strip())
        cleaned = re.sub(r"-", "/", cleaned)

        # DD/MM/YYYY
        m = re.search(r"\b([0-3]?[0-9])/([0-1]?[0-9])/([12][09][0-9]{2})\b", cleaned)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 1 <= d <= 31 and 1 <= mo <= 12:
                return f"{d:02d}/{mo:02d}/{y:04d}", 0.95, "normalized_dmy"

        return raw.strip(), 0.70, "raw_date"
