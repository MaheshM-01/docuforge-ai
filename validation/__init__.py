"""
Universal AI Document Intelligence Platform — Validation & Reconciliation Subsystem
Phase 7B: Exports validation domain models, execution findings, reports,
typed configuration schemas, and field-level deterministic validators.
"""

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ReconciliationMatchLevel,
    NodeRegistrationStatus,
    ValidationContext,
    ValidationFinding,
    RuleExecutionResult,
    FieldValidationResult,
    CrossFieldValidationResult,
    DocumentValidationReport,
    PacketReconciliationReport,
)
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
from validation.business_rules import (
    reconcile_invoice_totals,
    reconcile_line_items,
    reconcile_gst_tax_split,
    reconcile_chronological_dates,
)
from validation.reconciliation_rules import (
    reconcile_pan_across_documents,
    reconcile_names_across_documents,
    reconcile_gstin_pan_alignment,
    reconcile_bank_details,
    reconcile_address_pincodes,
    detect_duplicate_invoices_in_packet,
    reconcile_three_way_match,
)
from validation.decision_engine import (
    DecisionPolicy,
    DecisionEvaluationResult,
    ComplianceDecisionEngine,
    STANDARD_LEGAL_DISCLAIMER,
)
from validation.service import (
    DocumentValidationService,
    PacketReconciliationService,
)

__all__ = [
    # Models & Enums
    "ValidationSeverity",
    "ValidationStatus",
    "ComplianceVerdict",
    "ReconciliationMatchLevel",
    "NodeRegistrationStatus",
    "ValidationContext",
    "ValidationFinding",
    "RuleExecutionResult",
    "FieldValidationResult",
    "CrossFieldValidationResult",
    "DocumentValidationReport",
    "PacketReconciliationReport",
    # Configuration & Enums
    "RoundingMode",
    "FinancialSignPolicy",
    "DateFormatPreference",
    "PIIMaskingLevel",
    "RuleConfig",
    "FieldSignPolicy",
    "DocumentFinancialPolicy",
    "CurrencyConfig",
    "DatePolicyConfig",
    "PIIMaskingConfig",
    "MandatoryFieldsConfig",
    "ValidationConfig",
    # Field Validators
    "validate_pan",
    "validate_aadhaar",
    "validate_gstin",
    "validate_ifsc",
    "validate_phone",
    "validate_email",
    "validate_pincode",
    "validate_date",
    "validate_monetary_amount",
    "validate_mandatory_fields",
    # Business Rules
    "reconcile_invoice_totals",
    "reconcile_line_items",
    "reconcile_gst_tax_split",
    "reconcile_chronological_dates",
    # Reconciliation Rules
    "reconcile_pan_across_documents",
    "reconcile_names_across_documents",
    "reconcile_gstin_pan_alignment",
    "reconcile_bank_details",
    "reconcile_address_pincodes",
    "detect_duplicate_invoices_in_packet",
    "reconcile_three_way_match",
    # Decision Engine
    "DecisionPolicy",
    "DecisionEvaluationResult",
    "ComplianceDecisionEngine",
    "STANDARD_LEGAL_DISCLAIMER",
    # Master Services
    "DocumentValidationService",
    "PacketReconciliationService",
]
