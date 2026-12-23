"""
DocuForge AI — Field-Level Validation Test Suite
Phase 7B: Comprehensive unit tests covering:
  - PAN syntax, all 10 entity categories, and non-blocking surname initial checks
  - Aadhaar Verhoeff D8 checksum validation, DPDP masking, and leading digit guards
  - GSTIN structure, state code registry (including 97/99/26), and Mod-36 check digits
  - IFSC syntax and mandatory 5th-character '0' enforcement
  - Phone (E.164 normalization), Email (RFC 5322), and PIN Code validation
  - Gregorian date validity, leap-year handling, and ambiguous slash format preservation
  - Monetary Decimal parsing, malformed handling, and contextual financial sign policies
  - Document-specific mandatory field validation
"""

from decimal import Decimal
import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ValidationContext,
)
from validation.config import (
    ValidationConfig,
    DatePolicyConfig,
    DateFormatPreference,
    FinancialSignPolicy,
)
from validation.field_validators import (
    validate_pan,
    validate_aadhaar,
    validate_gstin,
    validate_ifsc,
    validate_phone,
    validate_email,
    validate_pincode,
    validate_date,
    validate_monetary_amount,
    validate_mandatory_fields,
)
from nlp.ner_engine import (
    generate_verhoeff_check_digit,
    calculate_gstin_check_digit,
)


class TestPANValidation:
    """Tests PAN format, entity categories, and surname corroboration."""

    def test_valid_individual_pan_with_matching_surname(self):
        res = validate_pan("ABCPS1234F", person_name="Vikram Sharma")
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == "ABCPS1234F"
        assert len(res.findings) == 0

    def test_valid_individual_pan_surname_mismatch_is_non_blocking_info(self):
        # 5th char 'S' vs surname 'Verma' (initial 'V')
        res = validate_pan("ABCPS1234F", person_name="Vikram Verma")
        assert res.status == ValidationStatus.VALID  # Non-blocking!
        assert len(res.findings) == 1
        assert res.findings[0].severity == ValidationSeverity.INFO
        assert res.findings[0].diagnostic_code == "INFO_PAN_SURNAME_INITIAL_MISMATCH"

    def test_valid_pan_all_entity_categories(self):
        categories = ["P", "C", "H", "F", "A", "T", "B", "L", "J", "G"]
        for cat in categories:
            pan = f"ABC{cat}E1234F"
            res = validate_pan(pan)
            assert res.status == ValidationStatus.VALID, f"Failed for category {cat}"

    def test_invalid_pan_category_character(self):
        # 'X' is not a valid category
        res = validate_pan("ABCXE1234F")
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_PAN_CATEGORY_UNKNOWN" for f in res.findings)

    def test_invalid_pan_syntax(self):
        # Digits in letter positions
        res = validate_pan("12345ABCDE")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_PAN_FORMAT_INVALID"

    def test_empty_pan(self):
        res = validate_pan("")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_PAN_EMPTY"


class TestAadhaarValidation:
    """Tests Aadhaar Verhoeff D8 checksum, DPDP masking, and leading digit rules."""

    def test_valid_aadhaar_verhoeff(self):
        # Build valid 12-digit number using Verhoeff generator
        prefix = "23456789012"
        chk = generate_verhoeff_check_digit(prefix)
        valid_uid = prefix + str(chk)

        res = validate_aadhaar(valid_uid)
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == f"XXXXXXXX{valid_uid[-4:]}"
        assert len(res.findings) == 0

    def test_aadhaar_verhoeff_checksum_transposition_error_fails(self):
        prefix = "23456789012"
        chk = generate_verhoeff_check_digit(prefix)
        # Transpose two middle digits
        invalid_uid = "23456879012" + str(chk)

        res = validate_aadhaar(invalid_uid)
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_AADHAAR_VERHOEFF_CHECKSUM_FAILED" for f in res.findings)
        # Ensure raw number is masked in findings
        assert "XXXXXXXX" in res.findings[0].masked_display_value

    def test_aadhaar_starting_with_zero_or_one_rejected(self):
        res0 = validate_aadhaar("012345678901")
        assert res0.status == ValidationStatus.INVALID
        assert res0.findings[0].diagnostic_code == "ERR_AADHAAR_INVALID_START_DIGIT"

        res1 = validate_aadhaar("112345678901")
        assert res1.status == ValidationStatus.INVALID
        assert res1.findings[0].diagnostic_code == "ERR_AADHAAR_INVALID_START_DIGIT"

    def test_aadhaar_invalid_length(self):
        res = validate_aadhaar("23456789")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_AADHAAR_LENGTH_INVALID"


class TestGSTINValidation:
    """Tests GSTIN 15-character structure, state registry, and Mod-36 check digits."""

    def test_valid_gstin_standard_state(self):
        # 27 = Maharashtra, ABCDE1234F = PAN, 1 = Entity, Z = default
        prefix = "27ABCDE1234F1Z"
        chk = calculate_gstin_check_digit(prefix)
        gstin = prefix + chk

        res = validate_gstin(gstin)
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == gstin
        assert len(res.findings) == 0

    def test_valid_gstin_special_codes(self):
        # 97 = Other Territory, 99 = Centre/SEZ, 26 = Merged Dadra & Nagar Haveli
        for code in ["97", "99", "26"]:
            prefix = f"{code}ABCDE1234F1Z"
            chk = calculate_gstin_check_digit(prefix)
            gstin = prefix + chk
            res = validate_gstin(gstin)
            assert res.status == ValidationStatus.VALID, f"Failed for state code {code}"

    def test_invalid_gstin_state_code(self):
        prefix = "00ABCDE1234F1Z"
        chk = calculate_gstin_check_digit(prefix)
        res = validate_gstin(prefix + chk)
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_GSTIN_STATE_CODE_INVALID" for f in res.findings)

    def test_invalid_gstin_mod36_checksum(self):
        prefix = "27ABCDE1234F1Z"
        # Tamper check digit
        tampered = prefix + "9" if calculate_gstin_check_digit(prefix) != "9" else prefix + "8"
        res = validate_gstin(tampered)
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_GSTIN_MOD36_CHECKSUM_FAILED" for f in res.findings)

    def test_gstin_char14_not_z_emits_warning(self):
        prefix = "27ABCDE1234F1A"
        chk = calculate_gstin_check_digit(prefix)
        res = validate_gstin(prefix + chk)
        assert any(f.diagnostic_code == "WARN_GSTIN_CHAR14_NOT_Z" for f in res.findings)


class TestIFSCAndContactValidation:
    """Tests IFSC, Phone, Email, and Pincode validators."""

    def test_valid_ifsc(self):
        res = validate_ifsc("HDFC0001234")
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == "HDFC0001234"

    def test_invalid_ifsc_fifth_character_not_zero(self):
        res = validate_ifsc("HDFC1001234")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_IFSC_SYNTAX_INVALID"

    def test_valid_phone_normalization(self):
        res = validate_phone("9876543210")
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == "+919876543210"

        res_e164 = validate_phone("+919876543210")
        assert res_e164.status == ValidationStatus.VALID
        assert res_e164.normalized_value == "+919876543210"

    def test_invalid_phone(self):
        res = validate_phone("12345")
        assert res.status == ValidationStatus.INVALID

    def test_valid_email(self):
        res = validate_email("finance.audit@company.org")
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == "finance.audit@company.org"

    def test_invalid_email(self):
        res = validate_email("invalid_email@")
        assert res.status == ValidationStatus.INVALID

    def test_valid_pincode(self):
        res = validate_pincode("560001")
        assert res.status == ValidationStatus.VALID

    def test_invalid_pincode_leading_zero(self):
        res = validate_pincode("060001")
        assert res.status == ValidationStatus.INVALID


class TestDateValidation:
    """Tests Gregorian validity, leap year validation, and ambiguous date preservation."""

    def test_valid_leap_year_date(self):
        res = validate_date("2024-02-29")
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == "2024-02-29"

    def test_invalid_non_leap_year_date(self):
        res = validate_date("2023-02-29")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_DATE_CALENDAR_INVALID"

    def test_ambiguous_date_slash_format_preserved(self):
        # 05/06/2023 could be May 6 or June 5
        pol = DatePolicyConfig(flag_ambiguous=True)
        res = validate_date("05/06/2023", policy=pol)
        assert res.status == ValidationStatus.AMBIGUOUS
        assert any(f.diagnostic_code == "WARN_AMBIGUOUS_DATE" for f in res.findings)
        assert res.normalized_value == ["2023-06-05", "2023-05-06"]


class TestMonetaryAndMandatoryFields:
    """Tests Decimal monetary parsing, sign policies, and document-specific mandatory fields."""

    def test_invoice_total_positive_only(self):
        cfg = ValidationConfig.create_default()
        res_valid = validate_monetary_amount("1500.50", field_name="total_amount", document_class="invoice", config=cfg)
        assert res_valid.status == ValidationStatus.VALID
        assert res_valid.normalized_value == Decimal("1500.50")

        # Negative total on invoice violates sign policy
        res_neg = validate_monetary_amount("-1500.50", field_name="total_amount", document_class="invoice", config=cfg)
        assert res_neg.status == ValidationStatus.INVALID
        assert any("ERR_SIGN_POLICY_VIOLATION" in f.diagnostic_code for f in res_neg.findings)

    def test_credit_note_permits_negative_total(self):
        cfg = ValidationConfig.create_default()
        # Negative total on credit note is legitimate accounting adjustment
        res = validate_monetary_amount("-250.00", field_name="total_amount", document_class="credit_note", config=cfg)
        assert res.status == ValidationStatus.VALID
        assert res.normalized_value == Decimal("-250.00")

    def test_malformed_monetary_string_fails_without_crashing(self):
        res = validate_monetary_amount("one_thousand_rupees", field_name="total_amount")
        assert res.status == ValidationStatus.INVALID
        assert res.findings[0].diagnostic_code == "ERR_MALFORMED_DECIMAL"

    def test_mandatory_fields_invoice(self):
        cfg = ValidationConfig.create_default()
        extracted = {"invoice_number": "INV-2026-001", "invoice_date": "2026-01-15"}  # missing total_amount
        findings = validate_mandatory_fields(extracted, document_class="invoice", config=cfg)
        assert len(findings) == 1
        assert findings[0].diagnostic_code == "ERR_MANDATORY_FIELD_MISSING"
        assert findings[0].target_field == "total_amount"

    def test_all_mandatory_fields_present(self):
        cfg = ValidationConfig.create_default()
        extracted = {"invoice_number": "INV-001", "invoice_date": "2026-01-15", "total_amount": "1000.00"}
        findings = validate_mandatory_fields(extracted, document_class="invoice", config=cfg)
        assert len(findings) == 0
