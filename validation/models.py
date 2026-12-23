"""
Universal AI Document Intelligence Platform — Validation Domain Models
Defines Pydantic v2 schemas for:
  - Validation findings, severities, and execution statuses
  - Contextual validation execution metadata and tenant/packet boundaries
  - Rule execution results with decomposed and non-fabricated confidence
  - Field-level and cross-field validation outcomes with exact Decimal precision
  - Document-level validation reports and multi-document packet reconciliation reports
  - PII masking safeguards (rejection of raw unmasked Aadhaar in finding messages)
"""

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
import re
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field, ConfigDict, field_validator, field_serializer

from nlp.entity_models import CoordinateMappingStatus


# ==============================================================================
# 1. Core Validation Enumerations
# ==============================================================================

class ValidationSeverity(str, Enum):
    """Severity classification for validation findings."""
    INFO = "info"           # Supporting evidence or informational note; non-blocking
    WARNING = "warning"     # Discrepancy requiring review; triggers review or pass_with_warnings
    ERROR = "error"         # Severe rule failure; triggers fail or manual_review
    CRITICAL = "critical"   # Fatal violation; forces failure (e.g., corrupted total, checksum failure)


class ValidationStatus(str, Enum):
    """Validation lifecycle states for rules, fields, and execution results."""
    VALID = "valid"                                 # Successfully passed validation
    INVALID = "invalid"                             # Failed rule or syntax check
    WARNING = "warning"                             # Passed with non-blocking warning
    AMBIGUOUS = "ambiguous"                         # Multiple competing candidate interpretations exist
    INSUFFICIENT_EVIDENCE = "insufficient_evidence" # Required evidence or context missing
    NOT_CHECKED = "not_checked"                     # Rule skipped or not applicable
    ERROR = "error"                                 # Execution error during rule evaluation


class ComplianceVerdict(str, Enum):
    """Final decision outcome emitted by the validation and decision engine."""
    PASS = "pass"
    PASS_WITH_WARNINGS = "pass_with_warnings"
    FAIL = "fail"
    MANUAL_REVIEW = "manual_review"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ReconciliationMatchLevel(str, Enum):
    """Granularity of cross-document entity alignment in multi-document packets."""
    EXACT_MATCH = "exact_match"                     # Character-for-character or exact cryptographic match
    NORMALIZED_MATCH = "normalized_match"           # Identical after canonical text normalization
    POSSIBLE_MATCH = "possible_match"               # High-confidence token similarity; requires human review
    MISMATCH = "mismatch"                           # Explicit discrepancy between documents
    INSUFFICIENT_EVIDENCE = "insufficient_evidence" # Missing corroborating evidence in packet


class NodeRegistrationStatus(str, Enum):
    """Explicit lifecycle status for knowledge graph node registration."""
    ADDED = "added"                                       # Newly registered in graph
    ALREADY_EXISTS_IDENTICAL = "already_exists_identical" # Safe idempotent re-registration
    REJECTED_CONFLICT = "rejected_conflict"               # Rejected due to attribute mismatch with existing node


# ==============================================================================
# 2. Validation Context
# ==============================================================================

SEMVER_REGEX = re.compile(r"^\d+\.\d+\.\d+$")
UNMASKED_AADHAAR_REGEX = re.compile(r"(?<!\d)(?:[2-9]\d{11}|[2-9]\d{3}\s\d{4}\s\d{4})(?!\d)")


class ValidationContext(BaseModel):
    """
    Runtime execution context for document validation.
    Encapsulates document identifiers, optional packet/tenant boundaries, and policy versions.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Target document identifier")
    packet_id: Optional[str] = Field(default=None, description="Optional containing packet identifier")
    tenant_id: Optional[str] = Field(default=None, description="Optional tenant scope identifier")
    document_class: str = Field(..., description="Document classification label")
    execution_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware timestamp of validation start"
    )
    policy_version: str = Field(default="1.0.0", description="Semantic policy version")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Safe execution metadata")

    @field_validator("document_id", "document_class")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only")
        return v.strip()

    @field_validator("execution_timestamp")
    @classmethod
    def validate_timezone_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v

    @field_validator("policy_version")
    @classmethod
    def validate_semver(cls, v: str) -> str:
        if not SEMVER_REGEX.match(v.strip()):
            raise ValueError(f"policy_version must be semantic version (e.g. 1.0.0), got '{v}'")
        return v.strip()


# ==============================================================================
# 3. Validation Finding
# ==============================================================================

class ValidationFinding(BaseModel):
    """
    Structured, immutable finding emitted when a validation rule detects a condition.
    Carries complete provenance, diagnostic codes, and safe masked display values.
    Strictly forbids raw 12-digit Aadhaar numbers in finding messages and observed values.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    finding_id: str = Field(..., description="Stable unique finding identifier")
    rule_id: str = Field(..., description="Stable rule identifier")
    rule_version: str = Field(default="1.0.0", description="Semantic rule version")
    severity: ValidationSeverity = Field(..., description="Severity classification")
    status: ValidationStatus = Field(default=ValidationStatus.INVALID, description="Finding outcome status")
    diagnostic_code: str = Field(..., description="Machine-readable diagnostic code")
    human_readable_message: str = Field(..., description="Human-readable explanation of discrepancy")
    document_id: str = Field(..., description="Source document identifier")
    page_number: Optional[int] = Field(default=None, ge=1, description="1-based page number")
    target_field: Optional[str] = Field(default=None, description="Target field name (e.g. pan_number, total_amount)")
    entity_id: Optional[str] = Field(default=None, description="Target Entity or GraphNode identifier")
    relationship_id: Optional[str] = Field(default=None, description="Target Relationship identifier")
    evidence_references: List[str] = Field(default_factory=list, description="Associated evidence references")
    masked_display_value: Optional[str] = Field(default=None, description="Safe masked display value only")
    expected_value: Optional[str] = Field(default=None, description="Expected value or range if safe to disclose")
    observed_value: Optional[str] = Field(default=None, description="Observed value (pre-masked if PII)")
    variance: Optional[Decimal] = Field(default=None, description="Numerical/financial discrepancy")
    remediation_guidance: Optional[str] = Field(default=None, description="Actionable hint for human reviewer")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware observation timestamp"
    )

    @field_validator("finding_id", "rule_id", "diagnostic_code", "human_readable_message", "document_id")
    @classmethod
    def validate_non_empty_strings(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only")
        return v.strip()

    @field_validator("rule_version")
    @classmethod
    def validate_rule_semver(cls, v: str) -> str:
        if not SEMVER_REGEX.match(v.strip()):
            raise ValueError(f"rule_version must be semantic version (e.g. 1.0.0), got '{v}'")
        return v.strip()

    @field_validator("timestamp")
    @classmethod
    def validate_finding_timezone(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v

    @field_validator("human_readable_message", "observed_value", "masked_display_value")
    @classmethod
    def reject_unmasked_aadhaar(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and UNMASKED_AADHAAR_REGEX.search(v):
            raise ValueError("Raw unmasked 12-digit Aadhaar number is strictly prohibited in ValidationFinding; must use masked format XXXXXXXX1234")
        return v

    @field_serializer("variance")
    def serialize_variance(self, v: Optional[Decimal], _info) -> Optional[str]:
        """Preserves exact Decimal precision in JSON serialization."""
        return str(v) if v is not None else None


# ==============================================================================
# 4. Rule, Field, and Cross-Field Results
# ==============================================================================

class RuleExecutionResult(BaseModel):
    """
    Result container for a single rule execution.
    Confidence defaults strictly to None; no fabricated confidence is permitted.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rule_id: str = Field(..., description="Rule identifier")
    rule_version: str = Field(default="1.0.0", description="Rule semantic version")
    status: ValidationStatus = Field(..., description="Rule execution status")
    findings: List[ValidationFinding] = Field(default_factory=list, description="Findings emitted by rule")
    execution_duration_ms: Optional[float] = Field(default=None, ge=0.0, description="Duration in ms when measured")
    error_diagnostic: Optional[str] = Field(default=None, description="Diagnostic message if execution failed")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence if calibrated, else None")

    @field_validator("rule_id")
    @classmethod
    def validate_rule_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("rule_id cannot be empty")
        return v.strip()


class FieldValidationResult(BaseModel):
    """
    Outcome of validating an individual extracted field.
    Confidence defaults strictly to None; original evidence references are preserved.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    field_name: str = Field(..., description="Field or entity attribute name")
    status: ValidationStatus = Field(..., description="Field validation status")
    findings: List[ValidationFinding] = Field(default_factory=list, description="Findings associated with field")
    normalized_value: Optional[Any] = Field(default=None, description="Normalized representation if safe")
    evidence_references: List[str] = Field(default_factory=list, description="Contributing evidence references")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence if calibrated, else None")

    @field_validator("field_name")
    @classmethod
    def validate_field_name(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("field_name cannot be empty")
        return v.strip()


class CrossFieldValidationResult(BaseModel):
    """
    Outcome of validating business rules spanning multiple fields (e.g. Subtotal + Tax = Total).
    Variance is represented as exact Decimal.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rule_id: str = Field(..., description="Cross-field rule identifier")
    status: ValidationStatus = Field(..., description="Validation outcome")
    findings: List[ValidationFinding] = Field(default_factory=list, description="Findings emitted")
    field_references: List[str] = Field(default_factory=list, description="Names of participating fields")
    variance: Optional[Decimal] = Field(default=None, description="Numerical discrepancy amount")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence if calibrated, else None")

    @field_validator("rule_id")
    @classmethod
    def validate_rule_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("rule_id cannot be empty")
        return v.strip()

    @field_serializer("variance")
    def serialize_variance(self, v: Optional[Decimal], _info) -> Optional[str]:
        return str(v) if v is not None else None


# ==============================================================================
# 5. Document and Packet Validation Reports
# ==============================================================================

class DocumentValidationReport(BaseModel):
    """
    Comprehensive validation assessment report for an individual document.
    Carries complete finding collections, rule execution summaries, and timing metrics.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Target document identifier")
    execution_id: str = Field(..., description="Unique validation execution identifier")
    verdict: ComplianceVerdict = Field(..., description="Overall document compliance verdict")
    findings: List[ValidationFinding] = Field(default_factory=list, description="All validation findings")
    rule_execution_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Summary counts (e.g. total_rules, passed_rules, failed_rules)"
    )
    field_results: Dict[str, FieldValidationResult] = Field(default_factory=dict)
    business_rule_results: Dict[str, CrossFieldValidationResult] = Field(default_factory=dict)
    start_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Validation start timestamp"
    )
    completion_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Validation completion timestamp"
    )
    policy_version: str = Field(default="1.0.0", description="Policy version evaluated")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Safe operational metadata")

    @field_validator("document_id", "execution_id")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()

    @field_validator("start_timestamp", "completion_timestamp")
    @classmethod
    def validate_report_timezone(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v


class PacketReconciliationReport(BaseModel):
    """
    Cross-document reconciliation assessment report for a multi-document packet.
    Scopes reconciliation within explicit packet and tenant boundaries.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    packet_id: str = Field(..., description="Containing packet identifier")
    tenant_id: Optional[str] = Field(default=None, description="Optional tenant scope identifier")
    document_references: List[str] = Field(default_factory=list, description="IDs of documents in packet")
    reconciliation_findings: List[ValidationFinding] = Field(
        default_factory=list,
        description="Findings generated across documents"
    )
    match_level: Optional[ReconciliationMatchLevel] = Field(
        default=None,
        description="Overall identity match alignment level"
    )
    verdict: ComplianceVerdict = Field(..., description="Overall packet compliance verdict")
    execution_metadata: Dict[str, Any] = Field(default_factory=dict, description="Execution metadata")
    start_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Reconciliation start timestamp"
    )
    completion_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Reconciliation completion timestamp"
    )
    policy_version: str = Field(default="1.0.0", description="Policy version evaluated")

    @field_validator("packet_id")
    @classmethod
    def validate_packet_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("packet_id cannot be empty")
        return v.strip()

    @field_validator("start_timestamp", "completion_timestamp")
    @classmethod
    def validate_packet_timezone(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v
