"""
Universal AI Document Intelligence Platform — Phase 6C Normalization Test Suite
Comprehensive unit tests covering:
  1. Date parsing across ISO 8601, DMY, MDY, and named textual months
  2. Leap-year and calendar validity enforcement (rejection of impossible dates)
  3. Ambiguity handling (no silent guessing, candidate preservation, review flagging)
  4. Zero-fabrication policy for incomplete/partial dates
  5. Monetary normalization using Python Decimal
  6. Independent currency detection (INR, USD, EUR, GBP, JPY, and unspecified)
  7. Accounting parentheses and debit/credit sign preservation
  8. Indian (Lakh/Crore) and International thousands grouping
  9. Malformed digit grouping diagnostics and OCR noise rejection
"""

from decimal import Decimal
import pytest

from nlp.normalization import (
    NormalizationStatus,
    DateFormatPreference,
    DateNormalizationResult,
    MonetaryNormalizationResult,
    DateNormalizer,
    MonetaryNormalizer,
    normalize_date,
    normalize_monetary,
)


class TestDateNormalization:
    """Test suite for date parsing, validation, and ISO 8601 normalization."""

    def test_unambiguous_dmy_slash_and_hyphen(self):
        # 25 is > 12, so must be DMY
        res1 = normalize_date("25/12/2023")
        assert res1.normalization_status == NormalizationStatus.NORMALIZED
        assert res1.normalized_value == "2023-12-25"
        assert not res1.is_ambiguous
        assert res1.day == 25
        assert res1.month == 12
        assert res1.year == 2023

        res2 = normalize_date("15-08-1947")
        assert res2.normalization_status == NormalizationStatus.NORMALIZED
        assert res2.normalized_value == "1947-08-15"

    def test_iso_standard_format(self):
        res = normalize_date("2024-01-31")
        assert res.normalization_status == NormalizationStatus.NORMALIZED
        assert res.normalized_value == "2024-01-31"
        assert not res.is_ambiguous

        res_slash = normalize_date("2024/05/18")
        assert res_slash.normalization_status == NormalizationStatus.NORMALIZED
        assert res_slash.normalized_value == "2024-05-18"

    def test_named_english_months(self):
        # DD Month YYYY
        res1 = normalize_date("25 Dec 2023")
        assert res1.normalization_status == NormalizationStatus.NORMALIZED
        assert res1.normalized_value == "2023-12-25"

        res2 = normalize_date("25-December-2023")
        assert res2.normalization_status == NormalizationStatus.NORMALIZED
        assert res2.normalized_value == "2023-12-25"

        # Month DD, YYYY
        res3 = normalize_date("August 15, 2022")
        assert res3.normalization_status == NormalizationStatus.NORMALIZED
        assert res3.normalized_value == "2022-08-15"

        # Ordinal numbers: 15th August 2024
        res4 = normalize_date("15th August 2024")
        assert res4.normalization_status == NormalizationStatus.NORMALIZED
        assert res4.normalized_value == "2024-08-15"

    def test_ambiguous_date_preserves_candidates_no_silent_guess(self):
        # 05/06/2023: could be 5th June or 6th May
        res = normalize_date("05/06/2023", strict_no_guess=True)
        assert res.normalization_status == NormalizationStatus.AMBIGUOUS
        assert res.is_ambiguous is True
        assert res.normalized_value is None  # Strict rule: No silent guessing!
        assert "2023-06-05" in res.candidate_values
        assert "2023-05-06" in res.candidate_values
        assert len(res.candidate_values) == 2
        assert len(res.degradation_reasons) > 0

    def test_identical_day_month_is_unambiguous(self):
        # 05/05/2023: day=5, month=5
        res = normalize_date("05/05/2023")
        assert res.normalization_status == NormalizationStatus.NORMALIZED
        assert res.normalized_value == "2023-05-05"
        assert not res.is_ambiguous

    def test_impossible_calendar_dates_rejected(self):
        # Feb 31 does not exist
        res1 = normalize_date("31/02/2025")
        assert res1.normalization_status == NormalizationStatus.INVALID
        assert res1.normalized_value is None

        # Leap year handling: 2023 is not leap, Feb 29 invalid
        res2 = normalize_date("29/02/2023")
        assert res2.normalization_status == NormalizationStatus.INVALID

        # 2024 is leap year: Feb 29 valid
        res3 = normalize_date("29/02/2024")
        assert res3.normalization_status == NormalizationStatus.NORMALIZED
        assert res3.normalized_value == "2024-02-29"

        # Day 32 is always invalid
        res4 = normalize_date("32/01/2024")
        assert res4.normalization_status == NormalizationStatus.INVALID

    def test_partial_dates_zero_fabrication(self):
        # "May 2023" should NOT invent day 01
        res1 = normalize_date("May 2023")
        assert res1.normalization_status == NormalizationStatus.PARTIAL
        assert res1.normalized_value is None

        res2 = normalize_date("2023")
        assert res2.normalization_status == NormalizationStatus.PARTIAL
        assert res2.normalized_value is None

    def test_empty_and_noise_handling(self):
        res1 = normalize_date("")
        assert res1.normalization_status == NormalizationStatus.UNPARSED

        res2 = normalize_date("NotADateString")
        assert res2.normalization_status == NormalizationStatus.UNPARSED


class TestMonetaryNormalization:
    """Test suite for Decimal monetary parsing, sign, and currency handling."""

    def test_indian_grouping_and_currency_symbols(self):
        # ₹1,25,000.50
        res1 = normalize_monetary("₹1,25,000.50")
        assert res1.normalization_status == NormalizationStatus.NORMALIZED
        assert isinstance(res1.normalized_amount, Decimal)
        assert res1.normalized_amount == Decimal("125000.50")
        assert res1.currency_code == "INR"
        assert not res1.is_negative

        # INR 125000.50
        res2 = normalize_monetary("INR 125000.50")
        assert res2.normalized_amount == Decimal("125000.50")
        assert res2.currency_code == "INR"

        # Rs. 1,250.00
        res3 = normalize_monetary("Rs. 1,250.00")
        assert res3.normalized_amount == Decimal("1250.00")
        assert res3.currency_code == "INR"

        # ₹ 1,250 (integer amount)
        res4 = normalize_monetary("₹ 1,250")
        assert res4.normalized_amount == Decimal("1250")
        assert res4.currency_code == "INR"

    def test_international_currencies(self):
        res_usd = normalize_monetary("$125,000.50")
        assert res_usd.normalized_amount == Decimal("125000.50")
        assert res_usd.currency_code == "USD"

        res_eur = normalize_monetary("€1.250,00")
        assert res_eur.normalized_amount == Decimal("1250.00")
        assert res_eur.currency_code == "EUR"

        res_gbp = normalize_monetary("£1,250.00")
        assert res_gbp.normalized_amount == Decimal("1250.00")
        assert res_gbp.currency_code == "GBP"

        res_jpy = normalize_monetary("¥12500")
        assert res_jpy.normalized_amount == Decimal("12500")
        assert res_jpy.currency_code == "JPY"

    def test_unknown_currency_never_silently_defaults_to_inr(self):
        # Plain number: currency MUST remain None
        res = normalize_monetary("1,250.00")
        assert res.normalized_amount == Decimal("1250.00")
        assert res.currency_code is None
        assert res.currency_symbol is None

    def test_accounting_negative_notation(self):
        # Parentheses (1,250.00)
        res1 = normalize_monetary("(1,250.00)")
        assert res1.normalized_amount == Decimal("-1250.00")
        assert res1.is_negative is True

        # Minus sign -1250.00
        res2 = normalize_monetary("-1250.00")
        assert res2.normalized_amount == Decimal("-1250.00")
        assert res2.is_negative is True

        # DR notation
        res3 = normalize_monetary("1,250.00 DR")
        assert res3.normalized_amount == Decimal("-1250.00")
        assert res3.is_negative is True

        # CR notation
        res4 = normalize_monetary("1,250.00 CR")
        assert res4.normalized_amount == Decimal("1250.00")
        assert res4.is_negative is False

    def test_large_indian_crores_lakhs(self):
        # ₹12,34,56,789.95
        res = normalize_monetary("₹12,34,56,789.95")
        assert res.normalized_amount == Decimal("123456789.95")
        assert res.currency_code == "INR"
        assert res.normalization_status == NormalizationStatus.NORMALIZED

    def test_ocr_noise_rejection_no_blind_letter_removal(self):
        # '12a50.00' has internal noise 'a' - must NOT silently strip to 1250.00!
        res = normalize_monetary("12a50.00")
        assert res.normalization_status == NormalizationStatus.INVALID
        assert res.normalized_amount is None
        assert "Non-numeric OCR noise" in res.degradation_reasons[0]

    def test_malformed_grouping_diagnostics(self):
        # '1,25,00.50' has malformed grouping before decimal (group of 2 instead of 3)
        res = normalize_monetary("1,25,00.50")
        assert res.is_ambiguous is True
        assert len(res.degradation_reasons) > 0
        assert res.normalized_amount == Decimal("12500.50")
