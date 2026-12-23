"""
DocuForge AI — Validation Configuration Engine Test Suite
Phase 7B Step 1: Tests for validation configuration defaults, rule versioning,
financial sign policies (Credit Notes, Refunds, Reversals), currency precision/quantization,
Decimal tolerances, PII masking, and JSON serialization.
"""

from decimal import Decimal
import json
import pytest
from pydantic import ValidationError

from validation.models import ValidationSeverity
from validation.config import (
    RoundingMode,
    FinancialSignPolicy,
    DateFormatPreference,
    PIIMaskingLevel,
    RuleConfig,
    FieldSignPolicy,
    DocumentFinancialPolicy,
    CurrencyConfig,
    DatePolicyConfig,
    PIIMaskingConfig,
    MandatoryFieldsConfig,
    ValidationConfig,
)


class TestRoundingModeAndSignPolicies:
    """Tests rounding mode mappings and financial sign logic."""

    def test_rounding_mode_mapping(self):
        assert RoundingMode.ROUND_HALF_UP.to_decimal_rounding() == "ROUND_HALF_UP"
        assert RoundingMode.ROUND_HALF_EVEN.to_decimal_rounding() == "ROUND_HALF_EVEN"

    def test_financial_sign_policy_positive_only(self):
        policy = FinancialSignPolicy.POSITIVE_ONLY
        assert policy.is_valid_sign(Decimal("10.50")) is True
        assert policy.is_valid_sign(Decimal("0.00")) is False
        assert policy.is_valid_sign(Decimal("-5.00")) is False

    def test_financial_sign_policy_non_negative(self):
        policy = FinancialSignPolicy.NON_NEGATIVE
        assert policy.is_valid_sign(Decimal("10.50")) is True
        assert policy.is_valid_sign(Decimal("0.00")) is True
        assert policy.is_valid_sign(Decimal("-0.01")) is False

    def test_financial_sign_policy_negative_only(self):
        policy = FinancialSignPolicy.NEGATIVE_ONLY
        assert policy.is_valid_sign(Decimal("-2.00")) is True
        assert policy.is_valid_sign(Decimal("0.00")) is False
        assert policy.is_valid_sign(Decimal("5.00")) is False

    def test_financial_sign_policy_non_positive(self):
        policy = FinancialSignPolicy.NON_POSITIVE
        assert policy.is_valid_sign(Decimal("-150.00")) is True
        assert policy.is_valid_sign(Decimal("0.00")) is True
        assert policy.is_valid_sign(Decimal("0.01")) is False

    def test_financial_sign_policy_any_sign(self):
        policy = FinancialSignPolicy.ANY_SIGN
        assert policy.is_valid_sign(Decimal("-100.00")) is True
        assert policy.is_valid_sign(Decimal("0.00")) is True
        assert policy.is_valid_sign(Decimal("100.00")) is True


class TestCurrencyConfiguration:
    """Tests currency precision, quantization, and tolerances."""

    def test_currency_config_quantization_inr(self):
        cfg = CurrencyConfig(currency_code="INR", precision=2, tolerance=Decimal("0.05"))
        amount = Decimal("145.6789")
        quantized = cfg.quantize(amount, rounding=RoundingMode.ROUND_HALF_UP)
        assert quantized == Decimal("145.68")

    def test_currency_config_quantization_jpy(self):
        cfg = CurrencyConfig(currency_code="JPY", precision=0, tolerance=Decimal("1.00"))
        amount = Decimal("1450.6")
        quantized = cfg.quantize(amount, rounding=RoundingMode.ROUND_HALF_UP)
        assert quantized == Decimal("1451")

    def test_currency_config_quantization_kwd(self):
        cfg = CurrencyConfig(currency_code="KWD", precision=3, tolerance=Decimal("0.010"))
        amount = Decimal("12.3456")
        quantized = cfg.quantize(amount, rounding=RoundingMode.ROUND_HALF_UP)
        assert quantized == Decimal("12.346")

    def test_currency_config_invalid_code_rejected(self):
        with pytest.raises(ValidationError):
            CurrencyConfig(currency_code="IN", precision=2)  # must be 3 letters
        with pytest.raises(ValidationError):
            CurrencyConfig(currency_code="123", precision=2)

    def test_currency_config_invalid_precision_rejected(self):
        with pytest.raises(ValidationError):
            CurrencyConfig(currency_code="USD", precision=-1)
        with pytest.raises(ValidationError):
            CurrencyConfig(currency_code="USD", precision=7)

    def test_currency_config_negative_tolerance_rejected(self):
        with pytest.raises(ValidationError):
            CurrencyConfig(currency_code="USD", precision=2, tolerance=Decimal("-0.01"))


class TestDocumentFinancialPolicies:
    """Tests document financial policies for credit notes, refunds, reversals, and invoices."""

    def test_invoice_financial_policy(self):
        doc_policy = DocumentFinancialPolicy(
            document_class="invoice",
            field_policies={
                "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.POSITIVE_ONLY),
                "subtotal_amount": FieldSignPolicy(field_name="subtotal_amount", allowed_sign=FinancialSignPolicy.NON_NEGATIVE),
                "line_item_quantity": FieldSignPolicy(field_name="line_item_quantity", allowed_sign=FinancialSignPolicy.ANY_SIGN)
            }
        )
        total_p = doc_policy.get_policy_for_field("total_amount")
        assert total_p.allowed_sign == FinancialSignPolicy.POSITIVE_ONLY
        assert total_p.allowed_sign.is_valid_sign(Decimal("1500.00")) is True
        assert total_p.allowed_sign.is_valid_sign(Decimal("-1500.00")) is False

        # Return item with negative quantity on invoice
        qty_p = doc_policy.get_policy_for_field("line_item_quantity")
        assert qty_p.allowed_sign.is_valid_sign(Decimal("-2")) is True

    def test_credit_note_financial_policy_permits_negative_amounts(self):
        doc_policy = DocumentFinancialPolicy(
            document_class="credit_note",
            default_sign=FinancialSignPolicy.NON_POSITIVE,
            field_policies={
                "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE),
                "subtotal_amount": FieldSignPolicy(field_name="subtotal_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE),
                "tax_amount": FieldSignPolicy(field_name="tax_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE)
            }
        )
        total_p = doc_policy.get_policy_for_field("total_amount")
        # Negative total is standard for credit notes
        assert total_p.allowed_sign.is_valid_sign(Decimal("-250.00")) is True
        # Positive without credit designation is rejected under non-positive policy
        assert total_p.allowed_sign.is_valid_sign(Decimal("250.00")) is False

    def test_refund_financial_policy_any_sign(self):
        doc_policy = DocumentFinancialPolicy(
            document_class="refund",
            field_policies={
                "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.ANY_SIGN)
            }
        )
        total_p = doc_policy.get_policy_for_field("total_amount")
        assert total_p.allowed_sign.is_valid_sign(Decimal("-500.00")) is True
        assert total_p.allowed_sign.is_valid_sign(Decimal("500.00")) is True


class TestRuleConfigAndOverrides:
    """Tests rule versioning and severity override behaviors."""

    def test_rule_config_valid_semver(self):
        rc = RuleConfig(rule_id="RULE_PAN", rule_version="2.1.0", enabled=True)
        assert rc.rule_version == "2.1.0"

    def test_rule_config_invalid_semver_rejected(self):
        with pytest.raises(ValidationError):
            RuleConfig(rule_id="RULE_PAN", rule_version="beta-1")

    def test_rule_config_empty_rule_id_rejected(self):
        with pytest.raises(ValidationError):
            RuleConfig(rule_id="   ")


class TestMasterValidationConfig:
    """Tests ValidationConfig defaults, overrides, and serialization round-trip."""

    def test_create_default_configuration(self):
        cfg = ValidationConfig.create_default()
        assert cfg.policy_id == "default_production_policy"
        assert cfg.default_currency == "INR"
        assert cfg.rounding_mode == RoundingMode.ROUND_HALF_UP
        assert cfg.default_tolerance == Decimal("0.05")

        # Currencies present
        assert "INR" in cfg.currency_configs
        assert "JPY" in cfg.currency_configs
        assert "KWD" in cfg.currency_configs
        assert cfg.get_currency_config("INR").precision == 2
        assert cfg.get_currency_config("JPY").precision == 0
        assert cfg.get_currency_config("KWD").precision == 3

        # Unlisted currency fallback
        gbp_cfg = cfg.get_currency_config("CAD")
        assert gbp_cfg.currency_code == "CAD"
        assert gbp_cfg.precision == 2
        assert gbp_cfg.tolerance == Decimal("0.05")

    def test_rule_enablement_and_severity_override(self):
        cfg = ValidationConfig(
            rules={
                "RULE_01": RuleConfig(rule_id="RULE_01", enabled=False),
                "RULE_02": RuleConfig(rule_id="RULE_02", severity_override=ValidationSeverity.WARNING)
            }
        )
        assert cfg.is_rule_enabled("RULE_01") is False
        assert cfg.is_rule_enabled("RULE_02") is True
        assert cfg.is_rule_enabled("RULE_UNLISTED") is True

        assert cfg.get_severity_override("RULE_02", default=ValidationSeverity.CRITICAL) == ValidationSeverity.WARNING
        assert cfg.get_severity_override("RULE_UNLISTED", default=ValidationSeverity.CRITICAL) == ValidationSeverity.CRITICAL

    def test_mandatory_fields_lookup(self):
        cfg = ValidationConfig.create_default()
        inv_mandatory = cfg.get_mandatory_fields("invoice")
        assert "invoice_number" in inv_mandatory
        assert "total_amount" in inv_mandatory

        pan_mandatory = cfg.get_mandatory_fields("pan_card")
        assert "pan_number" in pan_mandatory

        assert cfg.get_mandatory_fields("unknown_doc") == []

    def test_validation_config_json_round_trip(self):
        cfg = ValidationConfig.create_default()
        dumped = cfg.model_dump_json()
        loaded = ValidationConfig.model_validate_json(dumped)

        assert loaded.policy_id == cfg.policy_id
        assert loaded.default_tolerance == Decimal("0.05")
        assert loaded.get_currency_config("INR").tolerance == Decimal("0.05")
        assert loaded.date_policy.preference == DateFormatPreference.DMY
        assert loaded.pii_masking.mask_aadhaar is True
