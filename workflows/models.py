"""
Universal AI Document Intelligence Platform — Human Review & Correction Domain Models
Phase 8: Domain models for human review queues, field-level corrections, audit trails,
and revalidation workflows:
  - ReviewTask: Central unit of work for human review escalation
  - FieldCorrection: Granular field override record with audit provenance
  - ReviewerAnnotation: Reviewer comments, flags, and evidence region notes
  - ReviewAuditEntry: Immutable event log recording review actions and timestamped decisions
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict, field_validator

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ValidationFinding,
    DocumentValidationReport,
)


class ReviewTaskStatus(str, Enum):
    """Lifecycle status of a document review task."""
    PENDING = "pending"                 # Awaiting reviewer assignment or pick-up
    IN_REVIEW = "in_review"             # Currently locked by an active reviewer
    REVALIDATED = "revalidated"         # Corrections applied and automated revalidation run
    APPROVED = "approved"               # Reviewer accepted values or confirmed valid
    REJECTED = "rejected"               # Document rejected (unreadable, fraudulent, incorrect)
    ESCALATED = "escalated"             # Escalated to senior compliance or supervisor


class ReviewPriority(str, Enum):
    """Urgency classification for sorting the review queue."""
    CRITICAL = "critical"               # Blocked high-value transaction, regulatory deadline
    HIGH = "high"                       # Critical rule violation, fatal tax mismatch
    MEDIUM = "medium"                   # Name similarity review, ambiguous date
    LOW = "low"                         # Minor rounding discrepancy, optional field missing


class CorrectionAction(str, Enum):
    """Nature of reviewer intervention on an extracted field."""
    ACCEPT = "accept"                   # Confirm extracted candidate value is correct
    REJECT = "reject"                   # Confirm extracted candidate is wrong / discarded
    OVERRIDE_VALUE = "override_value"   # Replace extracted token with manually typed value
    FLAG_UNREADABLE = "flag_unreadable" # Mark region unreadable due to blur, tear, or occlusion


class FieldCorrection(BaseModel):
    """Individual field-level correction submitted by a human reviewer."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    correction_id: str = Field(..., description="Unique correction event ID")
    field_name: str = Field(..., description="Target field name (e.g. total_amount, pan_number)")
    original_value: Optional[str] = Field(default=None, description="Original extracted token")
    corrected_value: Optional[str] = Field(default=None, description="Reviewer-provided replacement value")
    action: CorrectionAction = Field(..., description="Intervention action taken")
    reason: str = Field(..., description="Reviewer explanation for the correction")
    reviewer_id: str = Field(..., description="Identity of reviewer performing the edit")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware timestamp of edit"
    )

    @field_validator("correction_id", "field_name", "reason", "reviewer_id")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only")
        return v.strip()


class ReviewerAnnotation(BaseModel):
    """Freeform comments, bounding box adjustments, or evidence tags added by reviewer."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    annotation_id: str
    reviewer_id: str
    comment: str
    page_number: Optional[int] = Field(default=None, ge=1)
    bbox_adjustment: Optional[List[float]] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReviewAuditEntry(BaseModel):
    """Immutable audit trail log entry capturing lifecycle changes to review tasks."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    entry_id: str
    task_id: str
    actor_id: str
    action: str                         # e.g. "assigned", "correction_applied", "revalidated", "approved"
    previous_status: Optional[ReviewTaskStatus] = None
    new_status: ReviewTaskStatus
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReviewTask(BaseModel):
    """
    Central review unit encapsulating the document validation report, active findings,
    pending/applied corrections, reviewer annotations, and full audit history.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str = Field(..., description="Unique task identifier (e.g. rev_task_001)")
    document_id: str = Field(..., description="Associated document identifier")
    packet_id: Optional[str] = Field(default=None, description="Containing packet ID if applicable")
    tenant_id: Optional[str] = Field(default=None, description="Tenant scope isolation ID")
    document_class: str = Field(..., description="Document classification label")
    priority: ReviewPriority = Field(default=ReviewPriority.MEDIUM)
    status: ReviewTaskStatus = Field(default=ReviewTaskStatus.PENDING)
    assigned_reviewer_id: Optional[str] = None
    validation_report: DocumentValidationReport
    corrections: List[FieldCorrection] = Field(default_factory=list)
    annotations: List[ReviewerAnnotation] = Field(default_factory=list)
    audit_trail: List[ReviewAuditEntry] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_at: Optional[datetime] = None

    @field_validator("task_id", "document_id", "document_class")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()
