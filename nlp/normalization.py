"""
Universal AI Document Intelligence Platform — Advanced Normalization Engine
Provides precision parsing, validation, and canonical normalization for:
  1. Calendar Dates:
     - ISO 8601 (YYYY-MM-DD), Indian/UK (DD/MM/YYYY), US (MM/DD/YYYY), Text Months (DD MMM YYYY)
     - Strict calendar validation (rejection of impossible dates like 31/02/2025)
     - Explicit ambiguity detection (no silent assumptions for ambiguous dates like 05/06/2023)
     - Candidate preservation and review flagging
     - Zero fabrication of missing day/month/year components
  2. Monetary & Numeric Amounts:
     - High-precision Decimal arithmetic (zero binary float IEEE 754 precision loss)
     - Independent currency detection (₹, INR, Rs., $, USD, €, EUR, £, GBP, ¥, JPY)
     - Strict unknown-currency handling (never silently defaults to INR)
     - Accounting parentheses negative notation `(1,250.00)` -> `-1250.00`
     - Indian lakh/crore grouping `1,25,000.50` and International grouping `125,000.50`
     - Malformed grouping detection and OCR noise rejection (e.g. `12a50.00`)
     - Zero external API or currency conversion dependency
"""

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import List, Optional, Tuple, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# ==============================================================================
# 1. Normalization Enumerations & Domain Models
# ==============================================================================

class NormalizationStatus(str, Enum):
    """Lifecycle status of a value normalization attempt."""
    NORMALIZED = "normalized"        # Successfully parsed into definitive canonical format
    AMBIGUOUS = "ambiguous"          # Multiple valid interpretations exist; review required
    INVALID = "invalid"              # Fails grammatical or calendar constraints (e.g. Feb 31)
    PARTIAL = "partial"              # Incomplete specification (e.g. month-year without day)
    UNPARSED = "unparsed"            # Unrecognized format or excessive noise


class DateFormatPreference(str, Enum):
    """Regional preference when resolving ambiguous date strings."""
    DMY = "DMY"                      # Day/Month/Year (Standard Indian, UK, European)
    MDY = "MDY"                      # Month/Day/Year (US standard)
    YMD = "YMD"                      # Year/Month/Day (ISO standard)


class DateNormalizationResult(BaseModel):
    """
    Structured outcome of calendar date normalization.
    Preserves raw text, parsed components, ambiguous interpretations, and audit notes.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    raw_value: str = Field(..., description="Verbatim raw input string")
    normalized_value: Optional[str] = Field(
        default=None,
        description="Canonical ISO 8601 date string (YYYY-MM-DD), or None if ambiguous/invalid",
    )
    candidate_values: List[str] = Field(
        default_factory=list,
        description="All plausible ISO 8601 interpretations when date is ambiguous",
    )
    normalization_status: NormalizationStatus
    is_ambiguous: bool = Field(default=False, description="True if multiple interpretations exist")
    degradation_reasons: List[str] = Field(default_factory=list)
    day: Optional[int] = None
    month: Optional[int] = None
    year: Optional[int] = None


class MonetaryNormalizationResult(BaseModel):
    """
    Structured outcome of monetary amount normalization.
    Preserves exact Decimal precision, currency provenance, sign, and grouping diagnostics.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    raw_value: str = Field(..., description="Verbatim raw input string")
    normalized_amount: Optional[Decimal] = Field(
        default=None,
        description="Exact Decimal monetary amount (negative for credit/debit notation)",
    )
    currency_code: Optional[str] = Field(
        default=None,
        description="ISO 4217 currency code (e.g. INR, USD, EUR, GBP), or None if unspecified",
    )
    currency_symbol: Optional[str] = Field(
        default=None,
        description="Detected currency symbol (e.g. ₹, $, €, £, Rs.)",
    )
    normalization_status: NormalizationStatus
    is_ambiguous: bool = Field(default=False, description="True if grouping or separators are suspect")
    is_negative: bool = Field(default=False, description="True if parentheses or minus indicate negative")
    degradation_reasons: List[str] = Field(default_factory=list)


class NumericNormalizationResult(BaseModel):
    """Structured outcome of general numeric normalization."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    raw_value: str
    normalized_number: Optional[Decimal] = None
    is_integer: bool = False
    normalization_status: NormalizationStatus
    degradation_reasons: List[str] = Field(default_factory=list)


# ==============================================================================
# 2. Date Normalizer Implementation
# ==============================================================================

MONTH_NAME_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


class DateNormalizer:
    """
    Enterprise-grade calendar date normalization engine.
    Strictly prevents silent data corruption and invalid date fabrication.
    """

    def __init__(self, default_preference: DateFormatPreference = DateFormatPreference.DMY):
        self.default_preference = default_preference

    @staticmethod
    def _is_valid_calendar_date(year: int, month: int, day: int) -> bool:
        """Validates real calendar existence including leap years."""
        try:
            date(year, month, day)
            return True
        except (ValueError, OverflowError):
            return False

    @staticmethod
    def _format_iso(year: int, month: int, day: int) -> str:
        return f"{year:04d}-{month:02d}-{day:02d}"

    def normalize(
        self,
        raw_text: str,
        preference: Optional[DateFormatPreference] = None,
        strict_no_guess: bool = True,
    ) -> DateNormalizationResult:
        """
        Normalizes a raw date string into canonical ISO 8601 (YYYY-MM-DD).

        Args:
            raw_text: Verbatim extracted text.
            preference: Optional regional preference (DMY or MDY) for ambiguous dates.
            strict_no_guess: If True, ambiguous dates return normalized_value=None and are flagged.

        Returns:
            DateNormalizationResult with candidates and provenance.
        """
        if not raw_text or not raw_text.strip():
            return DateNormalizationResult(
                raw_value=raw_text or "",
                normalization_status=NormalizationStatus.UNPARSED,
                degradation_reasons=["Empty or whitespace date input"],
            )

        clean = raw_text.strip()
        pref = preference or self.default_preference

        # Check for partial dates without day (e.g. "May 2023" or "2023")
        # Rule: Never invent missing day or month values!
        if re.match(r"^[A-Za-z]+\s+\d{4}$", clean) or re.match(r"^\d{4}$", clean):
            return DateNormalizationResult(
                raw_value=clean,
                normalization_status=NormalizationStatus.PARTIAL,
                degradation_reasons=["Incomplete date: missing day component (zero-fabrication policy)"],
            )

        # -------------------------------------------------------------
        # Pattern 1: Named English Month (e.g. "25 Dec 2023", "25-December-2023", "Dec 25, 2023")
        # -------------------------------------------------------------
        named_month_match = self._match_named_month(clean)
        if named_month_match is not None:
            day, month, year = named_month_match
            if not self._is_valid_calendar_date(year, month, day):
                return DateNormalizationResult(
                    raw_value=clean,
                    normalization_status=NormalizationStatus.INVALID,
                    degradation_reasons=[f"Impossible calendar date: day {day} is invalid for month {month}/{year}"],
                    day=day,
                    month=month,
                    year=year,
                )
            iso_str = self._format_iso(year, month, day)
            return DateNormalizationResult(
                raw_value=clean,
                normalized_value=iso_str,
                candidate_values=[iso_str],
                normalization_status=NormalizationStatus.NORMALIZED,
                is_ambiguous=False,
                day=day,
                month=month,
                year=year,
            )

        # -------------------------------------------------------------
        # Pattern 2: ISO Format (YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD)
        # -------------------------------------------------------------
        iso_match = re.match(r"^(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})$", clean)
        if iso_match:
            y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
            if not self._is_valid_calendar_date(y, m, d):
                return DateNormalizationResult(
                    raw_value=clean,
                    normalization_status=NormalizationStatus.INVALID,
                    degradation_reasons=[f"Impossible calendar date in ISO pattern: {y}-{m}-{d}"],
                    day=d,
                    month=m,
                    year=y,
                )
            iso_str = self._format_iso(y, m, d)
            return DateNormalizationResult(
                raw_value=clean,
                normalized_value=iso_str,
                candidate_values=[iso_str],
                normalization_status=NormalizationStatus.NORMALIZED,
                is_ambiguous=False,
                day=d,
                month=m,
                year=y,
            )

        # -------------------------------------------------------------
        # Pattern 3: Delimited Numeric Format (A/B/YYYY or A-B-YYYY or A.B.YYYY)
        # -------------------------------------------------------------
        numeric_match = re.match(r"^(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2,4})$", clean)
        if numeric_match:
            a, b, yr_raw = int(numeric_match.group(1)), int(numeric_match.group(2)), int(numeric_match.group(3))
            year = yr_raw + 2000 if yr_raw < 100 else yr_raw

            dmy_valid = self._is_valid_calendar_date(year, b, a)  # A=day, B=month
            mdy_valid = self._is_valid_calendar_date(year, a, b)  # A=month, B=day

            # Case 3A: Both interpretations are impossible
            if not dmy_valid and not mdy_valid:
                return DateNormalizationResult(
                    raw_value=clean,
                    normalization_status=NormalizationStatus.INVALID,
                    degradation_reasons=[f"Impossible calendar date under both DMY and MDY interpretations ({clean})"],
                )

            # Case 3B: Only DMY is valid (e.g. 25/06/2023 -> day 25 > 12)
            if dmy_valid and not mdy_valid:
                iso_str = self._format_iso(year, b, a)
                return DateNormalizationResult(
                    raw_value=clean,
                    normalized_value=iso_str,
                    candidate_values=[iso_str],
                    normalization_status=NormalizationStatus.NORMALIZED,
                    is_ambiguous=False,
                    day=a,
                    month=b,
                    year=year,
                )

            # Case 3C: Only MDY is valid (e.g. 06/25/2023 -> day 25 > 12)
            if mdy_valid and not dmy_valid:
                iso_str = self._format_iso(year, a, b)
                return DateNormalizationResult(
                    raw_value=clean,
                    normalized_value=iso_str,
                    candidate_values=[iso_str],
                    normalization_status=NormalizationStatus.NORMALIZED,
                    is_ambiguous=False,
                    day=b,
                    month=a,
                    year=year,
                )

            # Case 3D: Both are valid and identical (e.g. 05/05/2023)
            if a == b:
                iso_str = self._format_iso(year, a, a)
                return DateNormalizationResult(
                    raw_value=clean,
                    normalized_value=iso_str,
                    candidate_values=[iso_str],
                    normalization_status=NormalizationStatus.NORMALIZED,
                    is_ambiguous=False,
                    day=a,
                    month=a,
                    year=year,
                )

            # Case 3E: Ambiguous Date (e.g. 05/06/2023 -> 5th June or 6th May)
            dmy_iso = self._format_iso(year, b, a)
            mdy_iso = self._format_iso(year, a, b)
            candidates = [dmy_iso, mdy_iso] if pref == DateFormatPreference.DMY else [mdy_iso, dmy_iso]

            if strict_no_guess:
                return DateNormalizationResult(
                    raw_value=clean,
                    normalized_value=None,  # Strictly NO silent guessing!
                    candidate_values=candidates,
                    normalization_status=NormalizationStatus.AMBIGUOUS,
                    is_ambiguous=True,
                    degradation_reasons=[
                        f"Ambiguous calendar date: could be interpreted as DMY ({dmy_iso}) or MDY ({mdy_iso})"
                    ],
                )
            else:
                chosen = dmy_iso if pref == DateFormatPreference.DMY else mdy_iso
                return DateNormalizationResult(
                    raw_value=clean,
                    normalized_value=chosen,
                    candidate_values=candidates,
                    normalization_status=NormalizationStatus.AMBIGUOUS,
                    is_ambiguous=True,
                    degradation_reasons=["Ambiguous date resolved via regional preference"],
                )

        return DateNormalizationResult(
            raw_value=clean,
            normalization_status=NormalizationStatus.UNPARSED,
            degradation_reasons=[f"Unrecognized date grammar pattern: '{clean}'"],
        )

    def _match_named_month(self, text: str) -> Optional[Tuple[int, int, int]]:
        """Parses dates containing alphabetical English month names or abbreviations."""
        # Clean ordinal suffixes (1st, 2nd, 3rd, 4th, etc.)
        t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)

        # Pattern A: DD Month YYYY (e.g. "25 Dec 2023", "25-December-2023")
        m_a = re.match(r"^(\d{1,2})[\s\-\/]+([A-Za-z]+)[\s\-\/,]+(\d{2,4})$", t)
        if m_a:
            d_val = int(m_a.group(1))
            m_str = m_a.group(2).lower()
            y_val = int(m_a.group(3))
            if m_str in MONTH_NAME_MAP:
                year = y_val + 2000 if y_val < 100 else y_val
                return (d_val, MONTH_NAME_MAP[m_str], year)

        # Pattern B: Month DD, YYYY (e.g. "Dec 25, 2023", "August 15 2022")
        m_b = re.match(r"^([A-Za-z]+)[\s\-\/]+(\d{1,2})[\s\-\/,]+(\d{2,4})$", t)
        if m_b:
            m_str = m_b.group(1).lower()
            d_val = int(m_b.group(2))
            y_val = int(m_b.group(3))
            if m_str in MONTH_NAME_MAP:
                year = y_val + 2000 if y_val < 100 else y_val
                return (d_val, MONTH_NAME_MAP[m_str], year)

        return None


# ==============================================================================
# 3. Monetary & Numeric Normalizer Implementation
# ==============================================================================

CURRENCY_SYMBOLS: Dict[str, str] = {
    "₹": "INR",
    "rs.": "INR",
    "rs": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
}


class MonetaryNormalizer:
    """
    Precision monetary and financial amount normalizer.
    Enforces Decimal arithmetic and never silently assumes currency or discards noise.
    """

    @staticmethod
    def _detect_currency(text: str) -> Tuple[Optional[str], Optional[str], str]:
        """
        Extracts currency code and symbol, returning the remaining amount string.
        Does NOT silently assume INR when no currency is present.
        """
        clean = text.strip()
        detected_code = None
        detected_sym = None

        # Check currency symbols and keywords
        for sym_pattern, code in CURRENCY_SYMBOLS.items():
            pattern = re.compile(re.escape(sym_pattern), re.IGNORECASE)
            if pattern.search(clean):
                detected_code = code
                detected_sym = sym_pattern
                # Remove currency marker from string for amount parsing
                clean = pattern.sub("", clean).strip()
                break

        return detected_code, detected_sym, clean

    def normalize(self, raw_text: str) -> MonetaryNormalizationResult:
        """
        Normalizes a monetary string into an exact Python Decimal.

        Handles:
            - Indian grouping: ₹1,25,000.50
            - International grouping: $125,000.50
            - Accounting parentheses: (1,250.00) -> -1250.00
            - Negative indicators: -1250.00, 1250.00 DR
            - Rejection of noisy OCR strings with arbitrary letters (e.g. 12a50.00)
        """
        if not raw_text or not raw_text.strip():
            return MonetaryNormalizationResult(
                raw_value=raw_text or "",
                normalization_status=NormalizationStatus.UNPARSED,
                degradation_reasons=["Empty monetary string"],
            )

        original_text = raw_text.strip()
        curr_code, curr_sym, amt_str = self._detect_currency(original_text)

        is_negative = False
        degradations = []

        # Check for accounting parentheses e.g. (1,250.00) or (₹1,250)
        if amt_str.startswith("(") and amt_str.endswith(")"):
            is_negative = True
            amt_str = amt_str[1:-1].strip()

        # Check for trailing DR / CR accounting notations
        if re.search(r"\bdr\b", amt_str, re.IGNORECASE):
            is_negative = True
            amt_str = re.sub(r"\bdr\b", "", amt_str, flags=re.IGNORECASE).strip()
        elif re.search(r"\bcr\b", amt_str, re.IGNORECASE):
            amt_str = re.sub(r"\bcr\b", "", amt_str, flags=re.IGNORECASE).strip()

        # Check for leading or trailing minus
        if amt_str.startswith("-") or amt_str.endswith("-"):
            is_negative = True
            amt_str = amt_str.replace("-", "").strip()

        # Check for OCR corruption / arbitrary letters inside the numeric string
        # Rule: Do NOT remove arbitrary letters from noisy OCR strings!
        if re.search(r"[a-zA-Z]", amt_str):
            return MonetaryNormalizationResult(
                raw_value=original_text,
                currency_code=curr_code,
                currency_symbol=curr_sym,
                normalization_status=NormalizationStatus.INVALID,
                degradation_reasons=[f"Non-numeric OCR noise characters present in amount token: '{amt_str}'"],
            )

        # -------------------------------------------------------------
        # Grouping & Separator Analysis
        # -------------------------------------------------------------
        is_ambiguous = False

        # Detect European format: 1.250,00 or 1 250,00 (dot/space for thousands, comma for decimals)
        if re.match(r"^\d{1,3}(\.\d{3})*,\d{2}$", amt_str):
            clean_digits = amt_str.replace(".", "").replace(",", ".")
        # Standard format with commas: 1,25,000.50 or 125,000.50 or 1,250
        elif "," in amt_str:
            parts = amt_str.split(".")
            if len(parts) > 2:
                # Multiple decimal points
                return MonetaryNormalizationResult(
                    raw_value=original_text,
                    currency_code=curr_code,
                    currency_symbol=curr_sym,
                    normalization_status=NormalizationStatus.INVALID,
                    degradation_reasons=[f"Multiple decimal points detected: '{amt_str}'"],
                )

            int_part = parts[0]
            dec_part = parts[1] if len(parts) == 2 else ""

            # Check grouping validity (Indian vs International)
            groups = int_part.split(",")
            # First group can have 1..3 digits
            valid_grouping = True
            if not (1 <= len(groups[0]) <= 3):
                valid_grouping = False

            # Subsequent groups
            for i, grp in enumerate(groups[1:], 1):
                # Indian grouping: intermediate groups are 2 digits, last group before decimal is 3 digits
                # International grouping: all subsequent groups are 3 digits
                if len(grp) not in (2, 3):
                    valid_grouping = False
                    break

            # If last group before decimal is 2 digits (e.g. 1,25,00.50), that is malformed!
            if len(groups) > 1 and len(groups[-1]) != 3:
                valid_grouping = False
                is_ambiguous = True
                degradations.append("Malformed digit grouping: group preceding decimal separator is not 3 digits")

            if not valid_grouping and not is_ambiguous:
                is_ambiguous = True
                degradations.append("Irregular thousands digit grouping detected")

            clean_digits = int_part.replace(",", "") + ("." + dec_part if dec_part else "")
        else:
            clean_digits = amt_str.replace(" ", "")

        # Decimal Parsing
        try:
            val = Decimal(clean_digits)
            if is_negative:
                val = -abs(val)
            else:
                val = abs(val)

            status = NormalizationStatus.AMBIGUOUS if is_ambiguous else NormalizationStatus.NORMALIZED
            return MonetaryNormalizationResult(
                raw_value=original_text,
                normalized_amount=val,
                currency_code=curr_code,
                currency_symbol=curr_sym,
                normalization_status=status,
                is_ambiguous=is_ambiguous,
                is_negative=is_negative,
                degradation_reasons=degradations,
            )
        except InvalidOperation:
            return MonetaryNormalizationResult(
                raw_value=original_text,
                currency_code=curr_code,
                currency_symbol=curr_sym,
                normalization_status=NormalizationStatus.INVALID,
                degradation_reasons=[f"Failed to parse into valid Decimal: '{clean_digits}'"],
            )


# ==============================================================================
# 4. Functional Convenience APIs
# ==============================================================================

_DEFAULT_DATE_NORMALIZER = DateNormalizer()
_DEFAULT_MONEY_NORMALIZER = MonetaryNormalizer()


def normalize_date(
    raw_date: str,
    preference: Optional[DateFormatPreference] = None,
    strict_no_guess: bool = True,
) -> DateNormalizationResult:
    """Convenience helper to normalize a date string."""
    return _DEFAULT_DATE_NORMALIZER.normalize(raw_date, preference=preference, strict_no_guess=strict_no_guess)


def normalize_monetary(raw_amount: str) -> MonetaryNormalizationResult:
    """Convenience helper to normalize a monetary string."""
    return _DEFAULT_MONEY_NORMALIZER.normalize(raw_amount)
