"""
DocuForge Enterprise Telecom KYC - Domain & API Schemas (Pydantic v2)
Strict type definitions with field-level confidence, HITL manual review routing,
deep NLP analysis, and rich REST API contracts for frontend UI integration.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SubscriberStatus(str, Enum):
    INDIVIDUAL = "Individual"
    BULK = "Bulk"
    CORPORATE = "Corporate"
    FOREIGNER = "Foreigner"
    OUTSTATION = "Outstation"
    DATA_CARD = "Data card"


class Gender(str, Enum):
    MALE = "Male"
    FEMALE = "Female"
    TRANSGENDER = "Transgender"


class DecisionStatus(str, Enum):
    AUTO_APPROVED = "AUTO_APPROVED"
    MAP_TO_MANUAL_REVIEW = "MAP_TO_MANUAL_REVIEW"
    REJECTED = "REJECTED"


class FieldStatus(str, Enum):
    VERIFIED = "VERIFIED"
    FLAGGED_MANUAL_REVIEW = "FLAGGED_MANUAL_REVIEW"
    AUTO_CORRECTED = "AUTO_CORRECTED"
    REJECTED = "REJECTED"


class FieldExtraction(BaseModel):
    field_name: str
    value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    status: FieldStatus = Field(default=FieldStatus.VERIFIED)
    nlp_entity_type: Optional[str] = None
    bounding_box: Optional[Dict[str, float]] = None
    review_reason: Optional[str] = None


class ManualReviewItem(BaseModel):
    field_name: str
    extracted_value: Any
    confidence: float
    threshold: float
    status: FieldStatus
    bounding_box: Optional[Dict[str, float]] = None
    crop_image_path: Optional[str] = None
    reason: str
    suggested_correction: Optional[str] = None


class ManualReviewQueue(BaseModel):
    requires_human_review: bool
    escalation_level: str = Field(description="NONE | LOW | MEDIUM | HIGH | CRITICAL_FRAUD_RISK")
    total_flagged_fields: int
    items_to_review: List[ManualReviewItem] = Field(default_factory=list)
    reviewer_instructions: str


class NLPIntelligenceReport(BaseModel):
    name_signature_consistency_score: float = Field(ge=0.0, le=1.0)
    name_signature_match_verdict: str
    address_parsed_components: Dict[str, str]
    detected_scripts: List[str]
    phonetic_location_canonical: str
    named_entities_tagged: Optional[Dict[str, List[str]]] = None
    phonetic_matching_analysis: Optional[Dict[str, Any]] = None
    cross_entity_consistency: Optional[Dict[str, Any]] = None
    script_coverage_breakdown: Optional[Dict[str, float]] = None


class TelecomIdentifiers(BaseModel):
    serial_barcode: str
    existing_barcode_or_account: Optional[str] = None
    aadhaar_number: str
    allocated_mobile_number: str
    sim_iccid: str
    subscriber_status: SubscriberStatus = SubscriberStatus.INDIVIDUAL


class SubscriberPersonalDetails(BaseModel):
    first_name: str
    middle_name: Optional[str] = None
    last_name: str
    full_name: str
    father_or_husband_name: str
    nationality: str = "INDIAN"
    gender: Gender = Gender.MALE
    dob: str
    age: Optional[int] = None


class AddressDetails(BaseModel):
    house_or_flat: str
    street_or_village: str
    locality_or_tehsil: str
    city_or_district: str
    state: str
    pin_code: str
    alternate_contact_no: Optional[str] = None


class IdentityAndAddressProof(BaseModel):
    photo_id_type: str = "AADHAAR CARD"
    photo_id_number: str
    photo_id_issue_date: Optional[str] = None
    photo_id_place: Optional[str] = None
    photo_id_authority: Optional[str] = "UID"
    address_proof_type: str = "AADHAAR CARD"
    address_proof_number: str
    address_proof_issue_date: Optional[str] = None
    address_proof_authority: Optional[str] = "UID"


class POSRetailerDetails(BaseModel):
    retailer_name: str = Field(description="Name of Point of Sale / Retailer / Outlet")
    retailer_number: Optional[str] = Field(default=None, description="Retailer contact number or POS code")
    retailer_address: Optional[str] = Field(default=None, description="Retailer shop / outlet physical address")
    retailer_pincode: Optional[str] = Field(default=None, description="Retailer postal PIN code")
    stamp_detected: bool = Field(default=True, description="Whether retailer stamp was detected")


class EVOfficerDetails(BaseModel):
    officer_name: str = Field(description="Activating employee / EV officer name")
    designation: str = Field(default="Sales Officer", description="Officer designation")
    employee_id: str = Field(description="Airtel corporate Employee ID")
    activation_date: Optional[str] = Field(default=None, description="Date of verification / activation")
    stamp_detected: bool = Field(default=True, description="Whether employee stamp was verified")


class VisualEvidence(BaseModel):
    customer_photo_path: Optional[str] = None
    customer_signature_path: Optional[str] = None
    retailer_stamp_path: Optional[str] = None
    employee_stamp_path: Optional[str] = None


class AuditVerification(BaseModel):
    aadhaar_cross_match: bool
    aadhaar_checksum_valid: bool
    sim_iccid_valid: bool
    mobile_number_valid: bool
    pin_code_valid: bool
    customer_photo_detected: bool
    customer_signature_detected: bool
    retailer_stamp_detected: bool
    audit_flags: List[str] = Field(default_factory=list)


class AirtelCAFRecord(BaseModel):
    form_type: str = "Airtel Prepaid Customer Acquisition Form (CAF)"
    form_version: str = "Version November 2014 / AP Circle"
    decision: DecisionStatus
    overall_confidence: float = Field(ge=0.0, le=1.0)
    threshold_used: float = Field(default=0.85)
    manual_review_queue: ManualReviewQueue
    nlp_intelligence: NLPIntelligenceReport
    fields: Dict[str, FieldExtraction]
    identifiers: TelecomIdentifiers
    subscriber: SubscriberPersonalDetails
    address: AddressDetails
    permanent_address: Optional[AddressDetails] = None
    poi_poa: IdentityAndAddressProof
    pos_retailer: Optional[POSRetailerDetails] = None
    ev_officer: Optional[EVOfficerDetails] = None
    evidence: VisualEvidence
    audit: AuditVerification
    extraction_timestamp: str
    processing_time_ms: float


# =========================================================================
# FRONTEND API CONTRACTS (Pydantic v2 schemas for Frontend UI Developers)
# =========================================================================

class CAFRecordSummaryResponse(BaseModel):
    """Clean summary model for Table/DataGrid listing in the Frontend."""
    id: str
    serial_barcode: str
    full_name: str
    allocated_mobile_number: str
    aadhaar_number: str
    decision: str
    overall_confidence: float
    flagged_fields_count: int
    processing_time_ms: float
    created_at: datetime


class CAFRecordListResponse(BaseModel):
    """Paginated list response for Records Explorer."""
    items: List[CAFRecordSummaryResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class EvidenceURLs(BaseModel):
    """Direct web-accessible URLs for biometric crops displayed in Frontend viewer."""
    customer_photo_url: Optional[str] = None
    customer_signature_url: Optional[str] = None
    retailer_stamp_url: Optional[str] = None
    employee_stamp_url: Optional[str] = None


class ManualReviewItemResponse(BaseModel):
    """Item-level review schema for the HITL Human Review Console."""
    id: str
    record_id: str
    serial_barcode: str
    field_name: str
    extracted_value: Optional[str] = None
    confidence: float
    threshold: float
    status: str
    bounding_box: Optional[Dict[str, float]] = None
    crop_image_url: Optional[str] = None
    reason: str
    suggested_correction: Optional[str] = None
    resolved_value: Optional[str] = None
    resolved_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
    reviewer_notes: Optional[str] = None
    created_at: datetime


class ManualReviewQueueResponse(BaseModel):
    """List response for the HITL Review Queue console."""
    items: List[ManualReviewItemResponse]
    total_pending: int
    page: int
    page_size: int


class ReviewActionRequest(BaseModel):
    """Request payload submitted by human reviewer when correcting a flagged field."""
    resolved_value: str = Field(description="Corrected/verified value confirmed by human operator")
    resolved_by: str = Field(description="Operator username or employee ID")
    status: str = Field(default="RESOLVED", description="RESOLVED | REJECTED")
    notes: Optional[str] = Field(default=None, description="Optional auditor explanation")


class ReviewActionResponse(BaseModel):
    """Response returned upon resolving a manual review item."""
    success: bool
    item_id: str
    field_name: str
    resolved_value: str
    parent_record_decision: str
    message: str


class RecordDecisionOverrideRequest(BaseModel):
    """Payload for manual supervisor override of entire CAF decision."""
    decision: DecisionStatus = Field(description="AUTO_APPROVED | REJECTED")
    reviewer_id: str
    reason: str


class BatchCreateRequest(BaseModel):
    """Request to initiate automated bulk batch processing."""
    batch_name: str
    input_directory: Optional[str] = None
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    num_workers: int = Field(default=8, ge=1, le=32)


class BatchJobResponse(BaseModel):
    """Status & throughput metrics for an asynchronous batch processing job."""
    batch_id: str
    name: str
    status: str
    total_files: int
    processed_count: int
    auto_approved_count: int
    manual_review_count: int
    failed_count: int
    throughput_docs_per_sec: float
    progress_percent: float
    estimated_remaining_seconds: Optional[float] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class BatchJobListResponse(BaseModel):
    """List of batch jobs for batch manager dashboard."""
    items: List[BatchJobResponse]
    total: int


class AnalyticsDashboardResponse(BaseModel):
    """Executive KPI summary schema powering the Frontend Dashboard cards and charts."""
    total_documents_processed: int
    auto_approved_count: int
    manual_review_records_count: int
    rejected_count: int
    pending_review_fields_count: int
    auto_approval_rate_percent: float
    average_latency_ms: float
    daily_target_sla: int = 30000
    system_health: str = "OPTIMAL"
    accuracy_matrix: Optional[Dict[str, Any]] = None


# =========================================================================
# Multi-Page Dossier & Cross-Document Verification Schemas
# =========================================================================

class IDProofType(str, Enum):
    VOTER_ID = "VOTER_ID"
    AADHAAR = "AADHAAR"
    PAN = "PAN"
    DRIVING_LICENSE = "DRIVING_LICENSE"
    PASSPORT = "PASSPORT"
    UNKNOWN = "UNKNOWN"


class ExtractedIDProof(BaseModel):
    """Normalized structured identity document extracted from attached scan pages."""
    page_number: int
    doc_type: IDProofType
    doc_number_masked: str = Field(description="Aadhaar masked as XXXXXXXX1234; full number for Voter/PAN")
    holder_name: str
    father_or_husband_name: Optional[str] = None
    dob_or_year: Optional[str] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_address_bearing: bool = True
    raw_ocr_excerpt_sanitized: str = Field(description="Sanitized OCR text with PII redactions applied")


class CrossDocumentMatchReport(BaseModel):
    """Audit verification report comparing CAF declared details against attached physical ID proof."""
    name_similarity_score: float = Field(ge=0.0, le=1.0)
    name_match_status: str = Field(description="EXACT_MATCH | HIGH_CONSISTENCY | PARTIAL_MATCH | MISMATCH")
    father_name_similarity_score: float = Field(ge=0.0, le=1.0)
    father_name_match_status: str
    id_number_matches_caf_poi: bool
    address_overlap_score: float = Field(ge=0.0, le=1.0)
    overall_cross_match_score: float = Field(ge=0.0, le=1.0)
    verdict: str = Field(description="AUTO_APPROVED | HITL_REVIEW_REQUIRED | FRAUD_FLAG_REJECTED | NOT_APPLICABLE_SINGLE_PAGE")
    discrepancies: List[str] = Field(default_factory=list)


class DossierKYCRecord(BaseModel):
    """End-to-end composite output for a complete multi-page telecom subscriber dossier."""
    dossier_id: str
    total_pages: int
    caf_record: AirtelCAFRecord
    attached_id_proofs: List[ExtractedIDProof] = Field(default_factory=list)
    cross_document_match: Optional[CrossDocumentMatchReport] = None
    processing_time_ms: float
