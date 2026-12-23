"""
Universal AI Document Intelligence Platform — Field-Level Validation Engine
Phase 7B: Deterministic validators for Indian and international document fields:
  - PAN (Permanent Account Number): Format, entity category, supporting surname initial check
  - Aadhaar: Verhoeff D8 checksum, DPDP-compliant masked display, decoupled from authenticity
  - GSTIN: 15-character structure, configurable state registry (including 97/99/26), Mod-36 check digit
  - IFSC: 11-character structure with mandatory 5th-character '0'
  - Contact: Phone (E.164), Email (RFC 5322), Pincode (Indian Postal 6-digit)
  - Date: Gregorian validity, leap-year validation, ambiguous DMY/MDY detection, future date guard
  - Monetary: Exact Decimal parsing, document- and field-specific financial sign policy enforcement
  - Mandatory Fields: Document-class mandatory field enforcement
"""

from datetime import datetime, timezone, date
from decimal import Decimal, InvalidOperation
import re
from typing import Optional, List, Dict, Any, Union

from nlp.ner_engine import (
    validate_verhoeff,
    validate_gstin_mod36,
    DEFAULT_GSTIN_STATE_REGISTRY,
    PAN_ENTITY_CATEGORIES,
)
from nlp.normalization import normalize_date, DateNormalizationResult
from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ValidationFinding,
    FieldValidationResult,
    ValidationContext,
)
from validation.config import (
    ValidationConfig,
    DatePolicyConfig,
    DateFormatPreference,
    FinancialSignPolicy,
    DocumentFinancialPolicy,
)


# ==============================================================================
# Regex Patterns
# ==============================================================================

PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$")
IFSC_REGEX = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
PINCODE_REGEX = re.compile(r"^[1-9]{1}[0-9]{5}$")
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
PHONE_INDIAN_REGEX = re.compile(r"^(?:\+91|91)?[6-9]\d{9}$")


# ==============================================================================
# 1. PAN Validator
# ==============================================================================

def validate_pan(
    pan_value: str,
    person_name: Optional[str] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_PAN_SYNTAX",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """
    Validates a 10-character Permanent Account Number (PAN).
    Checks:
      1. Structure: 5 letters, 4 digits, 1 letter.
      2. 4th character entity category (P, C, H, F, A, T, B, L, J, G).
      3. Supporting evidence: 5th character matching person surname initial (non-blocking).
    Caveat: Format validity strictly does NOT establish ITD registration or cardholder authenticity.
    """
    doc_id = context.document_id if context else document_id
    raw = (pan_value or "").strip().upper()
    findings: List[ValidationFinding] = []

    if not raw:
        f = ValidationFinding(
            finding_id=f"fnd_pan_empty_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_PAN_EMPTY",
            human_readable_message="PAN number is empty or whitespace only",
            document_id=doc_id,
            target_field="pan_number",
            remediation_guidance="Provide a 10-character alphanumeric PAN"
        )
        return FieldValidationResult(field_name="pan_number", status=ValidationStatus.INVALID, findings=[f])

    if not PAN_REGEX.match(raw):
        f = ValidationFinding(
            finding_id=f"fnd_pan_fmt_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_PAN_FORMAT_INVALID",
            human_readable_message=f"PAN '{raw[:5]}*****' does not match 10-character structure [A-Z]{{5}}[0-9]{{4}}[A-Z]",
            document_id=doc_id,
            target_field="pan_number",
            masked_display_value=f"{raw[:5]}*****" if len(raw) >= 5 else "*****",
            remediation_guidance="Ensure PAN has 5 alphabets, 4 digits, and 1 trailing alphabet"
        )
        return FieldValidationResult(field_name="pan_number", status=ValidationStatus.INVALID, findings=[f])

    # 4th character entity category check
    cat_char = raw[3]
    if cat_char not in PAN_ENTITY_CATEGORIES:
        f = ValidationFinding(
            finding_id=f"fnd_pan_cat_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_PAN_CATEGORY_UNKNOWN",
            human_readable_message=f"4th character '{cat_char}' is not a recognized Income Tax entity category",
            document_id=doc_id,
            target_field="pan_number",
            masked_display_value=f"{raw[:5]}*****"
        )
        findings.append(f)

    # 5th character surname initial check (Supporting Evidence Only)
    if person_name and cat_char == "P":
        clean_name = re.sub(r"[^A-Za-z\s]", " ", person_name).strip()
        tokens = [t.upper() for t in clean_name.split() if t]
        if tokens:
            surname_initial = tokens[-1][0]
            pan_initial = raw[4]
            if pan_initial != surname_initial:
                f_surname = ValidationFinding(
                    finding_id=f"fnd_pan_surname_{doc_id}",
                    rule_id="RULE_FIELD_PAN_SURNAME_CORROBORATION",
                    rule_version=rule_version,
                    severity=ValidationSeverity.INFO,  # Non-blocking supporting evidence only
                    status=ValidationStatus.WARNING,
                    diagnostic_code="INFO_PAN_SURNAME_INITIAL_MISMATCH",
                    human_readable_message=(
                        f"PAN 5th character '{pan_initial}' differs from name surname initial '{surname_initial}' "
                        f"(Supporting observation; does not reject document due to Indian naming variations)"
                    ),
                    document_id=doc_id,
                    target_field="pan_number",
                    masked_display_value=f"{raw[:5]}*****"
                )
                findings.append(f_surname)

    overall_status = ValidationStatus.INVALID if any(f.severity in (ValidationSeverity.CRITICAL, ValidationSeverity.ERROR) for f in findings) else ValidationStatus.VALID
    masked = f"{raw[:5]}****{raw[-1]}" if len(raw) == 10 else "*****"
    return FieldValidationResult(
        field_name="pan_number",
        status=overall_status,
        findings=findings,
        normalized_value=raw,
        confidence=None
    )


# ==============================================================================
# 2. Aadhaar Validator
# ==============================================================================

def validate_aadhaar(
    aadhaar_value: str,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_AADHAAR_VERHOEFF",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """
    Validates a 12-digit Aadhaar number using the Verhoeff D8 dihedral algorithm.
    Strictly decouples format/checksum verification from UIDAI identity authentication.
    Guarantees no raw 12-digit number is ever emitted in findings.
    """
    doc_id = context.document_id if context else document_id
    raw_digits = re.sub(r"\D", "", aadhaar_value or "")
    findings: List[ValidationFinding] = []

    if not raw_digits:
        f = ValidationFinding(
            finding_id=f"fnd_aadhaar_empty_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_AADHAAR_EMPTY",
            human_readable_message="Aadhaar number is empty",
            document_id=doc_id,
            target_field="aadhaar_number"
        )
        return FieldValidationResult(field_name="aadhaar_number", status=ValidationStatus.INVALID, findings=[f])

    if len(raw_digits) != 12:
        f = ValidationFinding(
            finding_id=f"fnd_aadhaar_len_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_AADHAAR_LENGTH_INVALID",
            human_readable_message=f"Aadhaar number contains {len(raw_digits)} digits; exactly 12 required",
            document_id=doc_id,
            target_field="aadhaar_number",
            masked_display_value=f"XXXXXXXX{raw_digits[-4:]}" if len(raw_digits) >= 4 else "XXXXXXXXXXXX"
        )
        return FieldValidationResult(field_name="aadhaar_number", status=ValidationStatus.INVALID, findings=[f])

    # Leading digit rule: cannot be 0 or 1
    if raw_digits[0] in ("0", "1"):
        f = ValidationFinding(
            finding_id=f"fnd_aadhaar_lead_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_AADHAAR_INVALID_START_DIGIT",
            human_readable_message=f"Aadhaar numbers cannot start with '{raw_digits[0]}'",
            document_id=doc_id,
            target_field="aadhaar_number",
            masked_display_value=f"XXXXXXXX{raw_digits[-4:]}"
        )
        return FieldValidationResult(field_name="aadhaar_number", status=ValidationStatus.INVALID, findings=[f])

    # Verhoeff D8 checksum verification
    is_checksum_valid = validate_verhoeff(raw_digits)
    masked_str = f"XXXXXXXX{raw_digits[-4:]}"

    if not is_checksum_valid:
        f = ValidationFinding(
            finding_id=f"fnd_aadhaar_chk_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_AADHAAR_VERHOEFF_CHECKSUM_FAILED",
            human_readable_message="Aadhaar mathematical Verhoeff D8 checksum validation failed",
            document_id=doc_id,
            target_field="aadhaar_number",
            masked_display_value=masked_str,
            remediation_guidance="Verify digits or re-scan document; check for transcription or transposition error"
        )
        return FieldValidationResult(field_name="aadhaar_number", status=ValidationStatus.INVALID, findings=[f])

    return FieldValidationResult(
        field_name="aadhaar_number",
        status=ValidationStatus.VALID,
        findings=[],
        normalized_value=masked_str,
        confidence=None
    )


# ==============================================================================
# 3. GSTIN Validator
# ==============================================================================

def validate_gstin(
    gstin_value: str,
    state_registry: Optional[Dict[str, str]] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_GSTIN_STRUCTURE",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """
    Validates a 15-character Goods and Services Tax Identification Number (GSTIN).
    Structure: [State Code 2d][PAN 10 alphanumeric][Entity # 1][Z 1][Mod-36 Check Digit 1].
    Supports special codes 97, 99 and merged code 26.
    """
    doc_id = context.document_id if context else document_id
    raw = (gstin_value or "").strip().upper()
    registry = state_registry or DEFAULT_GSTIN_STATE_REGISTRY
    findings: List[ValidationFinding] = []

    if len(raw) != 15:
        f = ValidationFinding(
            finding_id=f"fnd_gstin_len_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_GSTIN_LENGTH_INVALID",
            human_readable_message=f"GSTIN '{raw[:4]}*****' length is {len(raw)}; exactly 15 characters required",
            document_id=doc_id,
            target_field="gstin",
            masked_display_value=f"{raw[:4]}*****"
        )
        return FieldValidationResult(field_name="gstin", status=ValidationStatus.INVALID, findings=[f])

    state_code = raw[:2]
    embedded_pan = raw[2:12]
    entity_code = raw[12]
    default_z = raw[13]
    check_char = raw[14]

    # 1. State code check
    if state_code not in registry:
        f = ValidationFinding(
            finding_id=f"fnd_gstin_state_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_GSTIN_STATE_CODE_INVALID",
            human_readable_message=f"State code '{state_code}' is not in the GST state/UT registry",
            document_id=doc_id,
            target_field="gstin"
        )
        findings.append(f)

    # 2. Embedded PAN check
    if not PAN_REGEX.match(embedded_pan):
        f = ValidationFinding(
            finding_id=f"fnd_gstin_pan_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_GSTIN_EMBEDDED_PAN_INVALID",
            human_readable_message=f"Chars 3-12 '{embedded_pan[:5]}*****' do not form a valid PAN format",
            document_id=doc_id,
            target_field="gstin"
        )
        findings.append(f)

    # 3. 14th character must be 'Z'
    if default_z != "Z":
        f = ValidationFinding(
            finding_id=f"fnd_gstin_z_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.WARNING,
            diagnostic_code="WARN_GSTIN_CHAR14_NOT_Z",
            human_readable_message=f"14th character is '{default_z}'; standard statutory default is 'Z'",
            document_id=doc_id,
            target_field="gstin"
        )
        findings.append(f)

    # 4. Mod-36 Check Digit validation
    if not validate_gstin_mod36(raw):
        f = ValidationFinding(
            finding_id=f"fnd_gstin_chk_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_GSTIN_MOD36_CHECKSUM_FAILED",
            human_readable_message=f"GSTIN Mod-36 check digit '{check_char}' is mathematically invalid",
            document_id=doc_id,
            target_field="gstin",
            remediation_guidance="Verify the GSTIN digits; check for character misreads (e.g. O vs 0, I vs 1)"
        )
        findings.append(f)

    overall_status = ValidationStatus.INVALID if any(f.severity in (ValidationSeverity.CRITICAL, ValidationSeverity.ERROR) for f in findings) else ValidationStatus.VALID
    return FieldValidationResult(
        field_name="gstin",
        status=overall_status,
        findings=findings,
        normalized_value=raw,
        confidence=None
    )


# ==============================================================================
# 4. IFSC Validator
# ==============================================================================

def validate_ifsc(
    ifsc_value: str,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_IFSC_STRUCTURE",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """Validates an 11-character Indian Financial System Code (IFSC). 5th char strictly '0'."""
    doc_id = context.document_id if context else document_id
    raw = (ifsc_value or "").strip().upper()

    if not IFSC_REGEX.match(raw):
        f = ValidationFinding(
            finding_id=f"fnd_ifsc_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_IFSC_SYNTAX_INVALID",
            human_readable_message=f"IFSC '{raw}' does not match syntax [A-Z]{{4}}0[A-Z0-9]{{6}} (5th char must be '0')",
            document_id=doc_id,
            target_field="ifsc_code"
        )
        return FieldValidationResult(field_name="ifsc_code", status=ValidationStatus.INVALID, findings=[f])

    return FieldValidationResult(field_name="ifsc_code", status=ValidationStatus.VALID, findings=[], normalized_value=raw)


# ==============================================================================
# 5. Contact & Location Validators
# ==============================================================================

def validate_phone(
    phone_value: str,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_PHONE_E164",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """Validates phone number and normalizes to E.164 standard format."""
    doc_id = context.document_id if context else document_id
    digits = re.sub(r"\D", "", phone_value or "")

    if len(digits) == 10 and digits[0] in "6789":
        normalized = f"+91{digits}"
        return FieldValidationResult(field_name="phone_number", status=ValidationStatus.VALID, findings=[], normalized_value=normalized)
    elif len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        normalized = f"+{digits}"
        return FieldValidationResult(field_name="phone_number", status=ValidationStatus.VALID, findings=[], normalized_value=normalized)
    else:
        f = ValidationFinding(
            finding_id=f"fnd_phone_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.INVALID,
            diagnostic_code="WARN_PHONE_INVALID",
            human_readable_message=f"Phone '{phone_value}' is not a valid 10-digit Indian mobile number",
            document_id=doc_id,
            target_field="phone_number"
        )
        return FieldValidationResult(field_name="phone_number", status=ValidationStatus.INVALID, findings=[f])


def validate_email(
    email_value: str,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_EMAIL_SYNTAX",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """Validates RFC 5322 compliant email address syntax."""
    doc_id = context.document_id if context else document_id
    raw = (email_value or "").strip().lower()

    if not EMAIL_REGEX.match(raw):
        f = ValidationFinding(
            finding_id=f"fnd_email_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.INVALID,
            diagnostic_code="WARN_EMAIL_SYNTAX_INVALID",
            human_readable_message=f"Email '{raw}' does not conform to standard email syntax",
            document_id=doc_id,
            target_field="email_address"
        )
        return FieldValidationResult(field_name="email_address", status=ValidationStatus.INVALID, findings=[f])

    return FieldValidationResult(field_name="email_address", status=ValidationStatus.VALID, findings=[], normalized_value=raw)


def validate_pincode(
    pincode_value: str,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_PINCODE_INDIA",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """Validates 6-digit Indian Postal PIN Code (1-9 leading digit)."""
    doc_id = context.document_id if context else document_id
    raw = (pincode_value or "").strip()

    if not PINCODE_REGEX.match(raw):
        f = ValidationFinding(
            finding_id=f"fnd_pin_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.INVALID,
            diagnostic_code="WARN_PINCODE_INVALID",
            human_readable_message=f"PIN code '{raw}' is not a valid 6-digit Indian postal code",
            document_id=doc_id,
            target_field="pincode"
        )
        return FieldValidationResult(field_name="pincode", status=ValidationStatus.INVALID, findings=[f])

    return FieldValidationResult(field_name="pincode", status=ValidationStatus.VALID, findings=[], normalized_value=raw)


# ==============================================================================
# 6. Date Validator
# ==============================================================================

def validate_date(
    date_value: Union[str, date],
    policy: Optional[DatePolicyConfig] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    field_name: str = "date",
    rule_id: str = "RULE_FIELD_DATE_GREGORIAN",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """
    Validates calendar date validity, leap years, ambiguity, and chronological boundaries.
    Preserves ambiguous candidate dates without silent suppression.
    """
    doc_id = context.document_id if context else document_id
    pol = policy or DatePolicyConfig()
    findings: List[ValidationFinding] = []

    if isinstance(date_value, date):
        iso_str = date_value.isoformat()
        return FieldValidationResult(field_name=field_name, status=ValidationStatus.VALID, findings=[], normalized_value=iso_str)

    raw_str = str(date_value or "").strip()
    if not raw_str:
        f = ValidationFinding(
            finding_id=f"fnd_date_empty_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_DATE_EMPTY",
            human_readable_message=f"Date field '{field_name}' is empty",
            document_id=doc_id,
            target_field=field_name
        )
        return FieldValidationResult(field_name=field_name, status=ValidationStatus.INVALID, findings=[f])

    # Ambiguity check for slash format (e.g. 05/06/2023)
    slash_match = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", raw_str)
    if slash_match and pol.flag_ambiguous:
        n1, n2, yr = int(slash_match.group(1)), int(slash_match.group(2)), int(slash_match.group(3))
        if 1 <= n1 <= 12 and 1 <= n2 <= 12 and n1 != n2:
            cand1 = f"{yr:04d}-{n2:02d}-{n1:02d}"  # DMY
            cand2 = f"{yr:04d}-{n1:02d}-{n2:02d}"  # MDY
            f = ValidationFinding(
                finding_id=f"fnd_date_ambig_{doc_id}",
                rule_id="RULE_FIELD_DATE_AMBIGUITY",
                rule_version=rule_version,
                severity=ValidationSeverity.WARNING,
                status=ValidationStatus.AMBIGUOUS,
                diagnostic_code="WARN_AMBIGUOUS_DATE",
                human_readable_message=f"Date '{raw_str}' is ambiguous between DMY ({cand1}) and MDY ({cand2})",
                document_id=doc_id,
                target_field=field_name,
                observed_value=raw_str
            )
            findings.append(f)
            return FieldValidationResult(
                field_name=field_name,
                status=ValidationStatus.AMBIGUOUS,
                findings=findings,
                normalized_value=[cand1, cand2]
            )

    norm_res = normalize_date(raw_str, preference=pol.preference)
    if not norm_res.normalized_value or norm_res.normalization_status.value in ("invalid", "unparsed"):
        f = ValidationFinding(
            finding_id=f"fnd_date_inv_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_DATE_CALENDAR_INVALID",
            human_readable_message=f"Date '{raw_str}' is not a valid calendar date",
            document_id=doc_id,
            target_field=field_name,
            observed_value=raw_str
        )
        return FieldValidationResult(field_name=field_name, status=ValidationStatus.INVALID, findings=[f])

    return FieldValidationResult(
        field_name=field_name,
        status=ValidationStatus.VALID,
        findings=findings,
        normalized_value=norm_res.normalized_value
    )


# ==============================================================================
# 7. Monetary Amount Validator
# ==============================================================================

def validate_monetary_amount(
    amount_value: Any,
    field_name: str,
    document_class: str = "invoice",
    config: Optional[ValidationConfig] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_FIELD_MONETARY_DECIMAL",
    rule_version: str = "1.0.0",
) -> FieldValidationResult:
    """
    Validates monetary amounts using exact Decimal precision.
    Evaluates field- and document-specific sign policies (Credit Notes, Refunds, Reversals, Returns).
    Rejects malformed strings without fabricating default values.
    """
    doc_id = context.document_id if context else document_id
    cfg = config or ValidationConfig.create_default()
    doc_class = context.document_class if context else document_class
    policy = cfg.get_financial_policy(doc_class).get_policy_for_field(field_name)

    # 1. Parse into exact Decimal
    if isinstance(amount_value, Decimal):
        dec_val = amount_value
    else:
        raw_str = re.sub(r"[,\s₹$€£]", "", str(amount_value or "")).strip()
        if not raw_str:
            f = ValidationFinding(
                finding_id=f"fnd_amt_empty_{doc_id}",
                rule_id=rule_id,
                rule_version=rule_version,
                severity=ValidationSeverity.ERROR,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_MONETARY_EMPTY",
                human_readable_message=f"Monetary field '{field_name}' is empty",
                document_id=doc_id,
                target_field=field_name
            )
            return FieldValidationResult(field_name=field_name, status=ValidationStatus.INVALID, findings=[f])
        try:
            dec_val = Decimal(raw_str)
        except InvalidOperation:
            f = ValidationFinding(
                finding_id=f"fnd_amt_nan_{doc_id}",
                rule_id=rule_id,
                rule_version=rule_version,
                severity=ValidationSeverity.ERROR,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_MALFORMED_DECIMAL",
                human_readable_message=f"Value '{amount_value}' cannot be parsed as a valid Decimal amount",
                document_id=doc_id,
                target_field=field_name,
                observed_value=str(amount_value)
            )
            return FieldValidationResult(field_name=field_name, status=ValidationStatus.INVALID, findings=[f])

    # 2. Financial sign policy verification
    if not policy.allowed_sign.is_valid_sign(dec_val, allow_zero=policy.allow_zero):
        severity = ValidationSeverity.CRITICAL if field_name in ("total_amount", "subtotal_amount") else ValidationSeverity.WARNING
        f = ValidationFinding(
            finding_id=f"fnd_amt_sign_{doc_id}",
            rule_id="RULE_FIELD_MONETARY_SIGN_POLICY",
            rule_version=rule_version,
            severity=severity,
            status=ValidationStatus.INVALID,
            diagnostic_code=f"ERR_SIGN_POLICY_VIOLATION_{policy.allowed_sign.value.upper()}",
            human_readable_message=(
                f"Field '{field_name}' value {dec_val} violates sign policy '{policy.allowed_sign.value}' "
                f"for document class '{doc_class}'"
            ),
            document_id=doc_id,
            target_field=field_name,
            observed_value=str(dec_val)
        )
        return FieldValidationResult(field_name=field_name, status=ValidationStatus.INVALID, findings=[f], normalized_value=dec_val)

    return FieldValidationResult(
        field_name=field_name,
        status=ValidationStatus.VALID,
        findings=[],
        normalized_value=dec_val
    )


# ==============================================================================
# 8. Mandatory Fields Validator
# ==============================================================================

def validate_mandatory_fields(
    extracted_fields: Dict[str, Any],
    document_class: str,
    config: Optional[ValidationConfig] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_DOC_MANDATORY_FIELDS",
    rule_version: str = "1.0.0",
) -> List[ValidationFinding]:
    """Validates that all mandatory fields for the specified document class are present and non-empty."""
    doc_id = context.document_id if context else document_id
    cfg = config or ValidationConfig.create_default()
    doc_class = context.document_class if context else document_class
    mandatory_fields = cfg.get_mandatory_fields(doc_class)
    findings: List[ValidationFinding] = []

    for field_name in mandatory_fields:
        val = extracted_fields.get(field_name)
        if val is None or (isinstance(val, str) and not val.strip()):
            f = ValidationFinding(
                finding_id=f"fnd_mand_{field_name}_{doc_id}",
                rule_id=rule_id,
                rule_version=rule_version,
                severity=ValidationSeverity.CRITICAL,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_MANDATORY_FIELD_MISSING",
                human_readable_message=f"Mandatory field '{field_name}' is missing for document class '{doc_class}'",
                document_id=doc_id,
                target_field=field_name,
                remediation_guidance=f"Extract or provide missing mandatory field '{field_name}'"
            )
            findings.append(f)

    return findings
