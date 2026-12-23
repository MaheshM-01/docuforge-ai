"""
Universal AI Document Intelligence Platform — REST API Schemas
Phase 11 Implementation:
  - Standardized Pydantic v2 schemas for all REST API endpoints
  - Document ingestion & processing requests/responses
  - Validation & compliance reporting requests/responses
  - Human review workflow queue & correction schemas
  - Knowledge graph traversal & packet synthesis requests/responses
  - RAG document question-answering schemas
"""

from datetime import datetime, timezone
from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict

from validation.models import ComplianceVerdict, ValidationSeverity
from workflows.models import ReviewPriority, ReviewTaskStatus
from rag.models import AnswerStatus, Citation


class APIStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    VALIDATION_FAILED = "validation_failed"


class BaseAPIResponse(BaseModel):
    """Standardized top-level API envelope."""
    status: APIStatus = APIStatus.SUCCESS
    message: str = "Operation completed successfully"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    error_details: Optional[Dict[str, Any]] = None


class HealthResponse(BaseAPIResponse):
    """System health and subsystem availability status."""
    service_name: str = "DocuForge AI Platform"
    version: str = "1.0.0"
    subsystems: Dict[str, str] = Field(default_factory=dict)


class ProcessDocumentRequest(BaseModel):
    """Request to process a single document or multi-document packet."""
    packet_id: str
    document_id: str
    document_type: str = "invoice"
    raw_text: Optional[str] = None
    extracted_fields: Dict[str, Any] = Field(default_factory=dict)
    tenant_id: Optional[str] = None


class ProcessDocumentResponse(BaseAPIResponse):
    """Response returned upon document/packet processing."""
    packet_id: str
    document_id: str
    decision: ComplianceVerdict
    entity_count: int
    findings_count: int
    review_task_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ValidateDocumentRequest(BaseModel):
    """Request to trigger validation and decision evaluation on extracted fields."""
    document_id: str
    document_type: str = "invoice"
    fields: Dict[str, Any] = Field(default_factory=dict)
    packet_id: str = "packet_default"
    tenant_id: Optional[str] = None


class ValidateDocumentResponse(BaseAPIResponse):
    """Response containing validation findings and final compliance decision."""
    document_id: str
    decision: ComplianceVerdict
    finding_counts: Dict[str, int] = Field(default_factory=dict)
    findings: List[Dict[str, Any]] = Field(default_factory=list)
    statutory_disclaimer: str


class ReviewCorrectionRequest(BaseModel):
    """Request to submit a field correction by a human reviewer."""
    reviewer_id: str
    field_name: str
    new_value: Any
    correction_reason: str = "Reviewer correction"


class ReviewActionResponse(BaseAPIResponse):
    """Response returned upon review workflow actions."""
    task_id: str
    review_status: ReviewTaskStatus
    updated_decision: Optional[ComplianceVerdict] = None


class GraphQueryRequest(BaseModel):
    """Request to query the knowledge graph."""
    packet_id: str
    entity_type: Optional[str] = None
    search_value: Optional[str] = None
    document_id: Optional[str] = None


class GraphPathRequest(BaseModel):
    """Request to find a semantic path between two entities or documents."""
    packet_id: str
    source_id: str
    target_id: str
    max_depth: int = 5


class RAGQueryRequest(BaseModel):
    """Request to answer a document question using grounded RAG."""
    query: str
    document_id: Optional[str] = None
    packet_id: Optional[str] = None
    top_k: int = 3


class RAGQueryResponse(BaseAPIResponse):
    """Response containing answer, citations, and DPDP masking."""
    query: str
    answer: str
    masked_answer: str
    grounding_status: AnswerStatus
    confidence: float
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    is_hallucination_prevented: bool
