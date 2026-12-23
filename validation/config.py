"""
Universal AI Document Intelligence Platform — Validation Configuration Engine
Phase 7B Step 1: Typed configuration models for validation rules, financial sign policies,
currency precision/rounding/tolerances, date interpretation, and PII masking.
Guarantees:
  - Document- and field-specific financial sign policies (supporting Credit Notes, Refunds, Reversals)
  - Explicit Decimal tolerances and rounding modes (no binary float rounding)
  - Currency-specific configuration (precision and tolerances)
  - Safe defaults with strict rejection of invalid configuration
  - Strict isolation from actual value validation (configuration only)
"""

from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_UP, ROUND_DOWN
from enum import Enum
import re
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field, ConfigDict, field_validator, field_serializer

from validation.models import ValidationSeverity, SEMVER_REGEX


# ==============================================================================
# 1. Configuration Enumerations
# ==============================================================================

class RoundingMode(str, Enum):
    """Explicit statutory and commercial rounding modes for Decimal arithmetic."""
    ROUND_HALF_UP = "ROUND_HALF_UP"       # Commercial / Indian GST Rule 53 default
    ROUND_HALF_EVEN = "ROUND_HALF_EVEN"   # Banker's rounding for financial ledgers
    ROUND_UP = "ROUND_UP"                 # Ceiling rounding
    ROUND_DOWN = "ROUND_DOWN"             # Floor / truncation rounding

    def to_decimal_rounding(self) -> str:
        """Maps to standard library decimal module rounding constant."""
        mapping = {
            RoundingMode.ROUND_HALF_UP: ROUND_HALF_UP,
            RoundingMode.ROUND_HALF_EVEN: ROUND_HALF_EVEN,
            RoundingMode.ROUND_UP: ROUND_UP,
            RoundingMode.ROUND_DOWN: ROUND_DOWN,
        }
        return mapping[self]


class FinancialSignPolicy(str, Enum):
    """Permitted algebraic signs for financial amounts, quantities, and adjustments."""
    POSITIVE_ONLY = "positive_only"       # Must be > 0 (e.g. forward invoice grand total)
    NON_NEGATIVE = "non_negative"         # Must be >= 0 (e.g. standard subtotal/tax)
    NEGATIVE_ONLY = "negative_only"       # Must be < 0 (e.g. return line item quantity)
    NON_POSITIVE = "non_positive"         # Must be <= 0 (e.g. credit note total, tax reversal)
    ANY_SIGN = "any_sign"                 # Unrestricted (+, -, 0; e.g. net variance, refund)

    def is_valid_sign(self, value: Decimal, allow_zero: bool = True) -> bool:
        """Evaluates whether a Decimal value satisfies this sign policy."""
        if not isinstance(value, Decimal):
            value = Decimal(str(value))

        if value == 0:
            if self == FinancialSignPolicy.POSITIVE_ONLY or self == FinancialSignPolicy.NEGATIVE_ONLY:
                return False
            return allow_zero

        if self == FinancialSignPolicy.POSITIVE_ONLY:
            return value > 0
        if self == FinancialSignPolicy.NON_NEGATIVE:
            return value >= 0
        if self == FinancialSignPolicy.NEGATIVE_ONLY:
            return value < 0
        if self == FinancialSignPolicy.NON_POSITIVE:
            return value <= 0
        if self == FinancialSignPolicy.ANY_SIGN:
            return True
        return False


class DateFormatPreference(str, Enum):
    """Preference for interpreting ambiguous slash-separated calendar dates."""
    DMY = "DMY"                           # Day-Month-Year (Standard India, UK, EU)
    MDY = "MDY"                           # Month-Day-Year (Standard US)
    YMD = "YMD"                           # Year-Month-Day (ISO 8601)
    STRICT_NON_AMBIGUOUS = "STRICT_NON_AMBIGUOUS" # Flag/reject ambiguous date formats


class PIIMaskingLevel(str, Enum):
    """Granularity of sensitive PII masking in validation outputs."""
    STRICT = "strict"                     # Partial masking: XXXXXXXX1234, XXXXX1234X
    FULL_REDACT = "full_redact"           # Complete redaction: [REDACTED_PII]
    DIAGNOSTIC_ONLY = "diagnostic_only"   # Masked with diagnostic length markers


# ==============================================================================
# 2. Rule and Field Configuration Models
# ==============================================================================

CURRENCY_CODE_REGEX = re.compile(r"^[A-Z]{3}$")


class RuleConfig(BaseModel):
    """Configuration options for an individual validation rule."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rule_id: str = Field(..., description="Stable rule identifier")
    enabled: bool = Field(default=True, description="Whether rule execution is active")
    rule_version: str = Field(default="1.0.0", description="Semantic version of rule")
    severity_override: Optional[ValidationSeverity] = Field(
        default=None,
        description="Optional policy severity override"
    )
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Rule-specific parameters")

    @field_validator("rule_id")
    @classmethod
    def validate_rule_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("rule_id cannot be empty")
        return v.strip()

    @field_validator("rule_version")
    @classmethod
    def validate_semver(cls, v: str) -> str:
        if not SEMVER_REGEX.match(v.strip()):
            raise ValueError(f"rule_version must be semantic version (e.g. 1.0.0), got '{v}'")
        return v.strip()


class FieldSignPolicy(BaseModel):
    """Sign policy definition for a specific field within a document class."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    field_name: str = Field(..., description="Entity or field identifier")
    allowed_sign: FinancialSignPolicy = Field(..., description="Permitted algebraic sign")
    allow_zero: bool = Field(default=True, description="Whether 0.00 is acceptable")
    description: str = Field(default="", description="Accounting rationale for sign constraint")

    @field_validator("field_name")
    @classmethod
    def validate_field_name(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("field_name cannot be empty")
        return v.strip()


class DocumentFinancialPolicy(BaseModel):
    """
    Document-specific financial policy mapping.
    Distinguishes standard forward invoices from Credit Notes, Refunds, Reversals, and Debit Notes.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_class: str = Field(..., description="Target document classification string")
    default_sign: FinancialSignPolicy = Field(
        default=FinancialSignPolicy.NON_NEGATIVE,
        description="Default sign for unlisted fields"
    )
    field_policies: Dict[str, FieldSignPolicy] = Field(
        default_factory=dict,
        description="Field-specific sign constraints"
    )

    @field_validator("document_class")
    @classmethod
    def validate_document_class(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("document_class cannot be empty")
        return v.strip().lower()

    def get_policy_for_field(self, field_name: str) -> FieldSignPolicy:
        """Returns specific policy if configured, otherwise synthesizes default."""
        field_key = field_name.strip().lower()
        if field_key in self.field_policies:
            return self.field_policies[field_key]
        return FieldSignPolicy(
            field_name=field_key,
            allowed_sign=self.default_sign,
            allow_zero=True,
            description="Default document policy fallback"
        )


class CurrencyConfig(BaseModel):
    """
    Currency-specific decimal precision, unit pricing, and mathematical tolerances.
    Rejects universal positive-only or single-tolerance assumptions.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    currency_code: str = Field(..., description="3-letter ISO 4217 currency code")
    precision: int = Field(default=2, ge=0, le=6, description="Decimal places for totals (e.g. 2 for INR, 0 for JPY, 3 for KWD)")
    tolerance: Decimal = Field(default=Decimal("0.05"), ge=Decimal("0.00"), description="Acceptable discrepancy for totals reconciliation")
    unit_price_precision: int = Field(default=4, ge=0, le=8, description="Decimal precision for micro-pricing and bulk goods")

    @field_validator("currency_code")
    @classmethod
    def validate_currency_code(cls, v: str) -> str:
        code = v.strip().upper()
        if not CURRENCY_CODE_REGEX.match(code):
            raise ValueError(f"currency_code must be a 3-letter ISO code (e.g. INR, USD), got '{v}'")
        return code

    @field_serializer("tolerance")
    def serialize_tolerance(self, v: Decimal, _info) -> str:
        return str(v)

    def quantize(self, amount: Decimal, rounding: RoundingMode = RoundingMode.ROUND_HALF_UP) -> Decimal:
        """Quantizes an amount to the currency's standard precision using the specified rounding mode."""
        step = Decimal(10) ** -self.precision
        return amount.quantize(step, rounding=rounding.to_decimal_rounding())


class DatePolicyConfig(BaseModel):
    """Configuration for calendar date validation and ambiguity resolution."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    preference: DateFormatPreference = Field(default=DateFormatPreference.DMY)
    flag_ambiguous: bool = Field(default=True, description="Whether to flag DMY/MDY ambiguous dates")
    allow_future_dates: bool = Field(default=False, description="Whether future document dates are permitted")
    future_date_tolerance_days: int = Field(default=1, ge=0, description="Buffer days to absorb timezone variance")
    max_past_years: int = Field(default=100, ge=1, le=150, description="Maximum historical age before flagging")


class PIIMaskingConfig(BaseModel):
    """Configuration for sensitive identifier masking in validation outputs."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    masking_level: PIIMaskingLevel = Field(default=PIIMaskingLevel.STRICT)
    mask_aadhaar: bool = Field(default=True)
    mask_pan: bool = Field(default=True)
    mask_bank_account: bool = Field(default=True)
    mask_phone: bool = Field(default=False)
    mask_email: bool = Field(default=False)
    mask_char: str = Field(default="X", min_length=1, max_length=1)


class MandatoryFieldsConfig(BaseModel):
    """Document-class specific mandatory and optional field lists."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_class: str = Field(..., description="Target document class")
    mandatory_fields: List[str] = Field(default_factory=list)
    optional_fields: List[str] = Field(default_factory=list)

    @field_validator("document_class")
    @classmethod
    def validate_document_class(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("document_class cannot be empty")
        return v.strip().lower()


# ==============================================================================
# 3. Master Validation Configuration
# ==============================================================================

class ValidationConfig(BaseModel):
    """
    Master configuration container for Document Validation and Reconciliation.
    Aggregates rule toggles, financial sign policies, currency definitions, and date policies.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    policy_id: str = Field(default="default_policy", description="Policy identifier")
    policy_version: str = Field(default="1.0.0", description="Semantic policy version")
    rules: Dict[str, RuleConfig] = Field(default_factory=dict, description="Rule configurations by rule_id")
    document_financial_policies: Dict[str, DocumentFinancialPolicy] = Field(
        default_factory=dict,
        description="Financial sign policies keyed by document_class"
    )
    currency_configs: Dict[str, CurrencyConfig] = Field(
        default_factory=dict,
        description="Currency precision and tolerances keyed by ISO code"
    )
    default_currency: str = Field(default="INR", description="Fallback ISO currency code")
    rounding_mode: RoundingMode = Field(default=RoundingMode.ROUND_HALF_UP)
    default_tolerance: Decimal = Field(default=Decimal("0.05"), ge=Decimal("0.00"))
    date_policy: DatePolicyConfig = Field(default_factory=DatePolicyConfig)
    pii_masking: PIIMaskingConfig = Field(default_factory=PIIMaskingConfig)
    mandatory_fields_by_class: Dict[str, MandatoryFieldsConfig] = Field(default_factory=dict)

    @field_validator("policy_id")
    @classmethod
    def validate_policy_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("policy_id cannot be empty")
        return v.strip()

    @field_validator("policy_version")
    @classmethod
    def validate_policy_semver(cls, v: str) -> str:
        if not SEMVER_REGEX.match(v.strip()):
            raise ValueError(f"policy_version must be semantic version (e.g. 1.0.0), got '{v}'")
        return v.strip()

    @field_validator("default_currency")
    @classmethod
    def validate_default_currency(cls, v: str) -> str:
        code = v.strip().upper()
        if not CURRENCY_CODE_REGEX.match(code):
            raise ValueError(f"default_currency must be a 3-letter code, got '{v}'")
        return code

    @field_serializer("default_tolerance")
    def serialize_default_tolerance(self, v: Decimal, _info) -> str:
        return str(v)

    def is_rule_enabled(self, rule_id: str) -> bool:
        """Checks if a rule is enabled; defaults to True if unlisted."""
        rule = self.rules.get(rule_id.strip())
        return rule.enabled if rule is not None else True

    def get_severity_override(self, rule_id: str, default: ValidationSeverity) -> ValidationSeverity:
        """Returns configured severity override or defaults to rule's standard severity."""
        rule = self.rules.get(rule_id.strip())
        if rule and rule.severity_override:
            return rule.severity_override
        return default

    def get_currency_config(self, currency_code: Optional[str] = None) -> CurrencyConfig:
        """Returns currency configuration for code or falls back to default_currency."""
        code = (currency_code or self.default_currency).strip().upper()
        if code in self.currency_configs:
            return self.currency_configs[code]
        # Return synthesized default for unlisted valid code
        return CurrencyConfig(
            currency_code=code,
            precision=2,
            tolerance=self.default_tolerance,
            unit_price_precision=4
        )

    def get_financial_policy(self, document_class: str) -> DocumentFinancialPolicy:
        """Returns document-specific financial policy or fallback policy."""
        doc_key = document_class.strip().lower()
        if doc_key in self.document_financial_policies:
            return self.document_financial_policies[doc_key]
        return DocumentFinancialPolicy(
            document_class=doc_key,
            default_sign=FinancialSignPolicy.NON_NEGATIVE
        )

    def get_mandatory_fields(self, document_class: str) -> List[str]:
        """Returns mandatory field names configured for document class."""
        doc_key = document_class.strip().lower()
        cfg = self.mandatory_fields_by_class.get(doc_key)
        return cfg.mandatory_fields if cfg else []

    @classmethod
    def create_default(cls) -> "ValidationConfig":
        """
        Factory producing production-grade default configuration with standard Indian/international
        currencies, statutory rounding, credit note/refund policies, and mandatory field requirements.
        """
        # 1. Standard currencies
        currencies = {
            "INR": CurrencyConfig(currency_code="INR", precision=2, tolerance=Decimal("0.05"), unit_price_precision=4),
            "USD": CurrencyConfig(currency_code="USD", precision=2, tolerance=Decimal("0.05"), unit_price_precision=4),
            "EUR": CurrencyConfig(currency_code="EUR", precision=2, tolerance=Decimal("0.05"), unit_price_precision=4),
            "GBP": CurrencyConfig(currency_code="GBP", precision=2, tolerance=Decimal("0.05"), unit_price_precision=4),
            "JPY": CurrencyConfig(currency_code="JPY", precision=0, tolerance=Decimal("1.00"), unit_price_precision=2),
            "KWD": CurrencyConfig(currency_code="KWD", precision=3, tolerance=Decimal("0.010"), unit_price_precision=4),
        }

        # 2. Document Financial Policies (Honoring legitimate accounting adjustments)
        financial_policies = {
            "invoice": DocumentFinancialPolicy(
                document_class="invoice",
                default_sign=FinancialSignPolicy.NON_NEGATIVE,
                field_policies={
                    "subtotal_amount": FieldSignPolicy(field_name="subtotal_amount", allowed_sign=FinancialSignPolicy.NON_NEGATIVE),
                    "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.POSITIVE_ONLY, allow_zero=False),
                    "tax_amount": FieldSignPolicy(field_name="tax_amount", allowed_sign=FinancialSignPolicy.NON_NEGATIVE),
                    "discount_amount": FieldSignPolicy(field_name="discount_amount", allowed_sign=FinancialSignPolicy.NON_NEGATIVE),
                    "line_item_quantity": FieldSignPolicy(field_name="line_item_quantity", allowed_sign=FinancialSignPolicy.ANY_SIGN, description="Permits negative return lines"),
                    "line_item_unit_price": FieldSignPolicy(field_name="line_item_unit_price", allowed_sign=FinancialSignPolicy.POSITIVE_ONLY),
                }
            ),
            "credit_note": DocumentFinancialPolicy(
                document_class="credit_note",
                default_sign=FinancialSignPolicy.NON_POSITIVE,
                field_policies={
                    "subtotal_amount": FieldSignPolicy(field_name="subtotal_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE),
                    "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.ANY_SIGN, description="Negative or signed positive with credit designation"),
                    "tax_amount": FieldSignPolicy(field_name="tax_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE, description="Tax credit reversal"),
                    "line_item_quantity": FieldSignPolicy(field_name="line_item_quantity", allowed_sign=FinancialSignPolicy.ANY_SIGN),
                }
            ),
            "refund": DocumentFinancialPolicy(
                document_class="refund",
                default_sign=FinancialSignPolicy.ANY_SIGN,
                field_policies={
                    "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.ANY_SIGN),
                }
            ),
            "reversal": DocumentFinancialPolicy(
                document_class="reversal",
                default_sign=FinancialSignPolicy.NON_POSITIVE,
                field_policies={
                    "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.NON_POSITIVE),
                }
            ),
            "debit_note": DocumentFinancialPolicy(
                document_class="debit_note",
                default_sign=FinancialSignPolicy.NON_NEGATIVE,
                field_policies={
                    "total_amount": FieldSignPolicy(field_name="total_amount", allowed_sign=FinancialSignPolicy.POSITIVE_ONLY, allow_zero=False),
                }
            ),
        }

        # 3. Mandatory Fields
        mandatory = {
            "invoice": MandatoryFieldsConfig(
                document_class="invoice",
                mandatory_fields=["invoice_number", "invoice_date", "total_amount"],
                optional_fields=["due_date", "purchase_order_number", "tax_amount", "subtotal_amount"]
            ),
            "pan_card": MandatoryFieldsConfig(
                document_class="pan_card",
                mandatory_fields=["pan_number", "person_name"],
                optional_fields=["date_of_birth", "father_name"]
            ),
            "aadhaar_card": MandatoryFieldsConfig(
                document_class="aadhaar_card",
                mandatory_fields=["aadhaar_number", "person_name"],
                optional_fields=["date_of_birth", "gender", "address_full"]
            ),
            "bank_statement": MandatoryFieldsConfig(
                document_class="bank_statement",
                mandatory_fields=["bank_account_number", "bank_name"],
                optional_fields=["ifsc_code", "person_name", "organization_name"]
            ),
        }

        return cls(
            policy_id="default_production_policy",
            policy_version="1.0.0",
            currency_configs=currencies,
            default_currency="INR",
            rounding_mode=RoundingMode.ROUND_HALF_UP,
            default_tolerance=Decimal("0.05"),
            document_financial_policies=financial_policies,
            mandatory_fields_by_class=mandatory,
            date_policy=DatePolicyConfig(
                preference=DateFormatPreference.DMY,
                flag_ambiguous=True,
                allow_future_dates=False,
                future_date_tolerance_days=1,
                max_past_years=100
            ),
            pii_masking=PIIMaskingConfig(
                masking_level=PIIMaskingLevel.STRICT,
                mask_aadhaar=True,
                mask_pan=True,
                mask_bank_account=True
            ),
        )
