"""
DocuForge Enterprise Telecom KYC - Domain Models (Pydantic v2)
Strict type definitions with field-level confidence, HITL manual review routing, and deep NLP analysis.
"""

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


class TelecomIdentifiers(BaseModel):
    serial_barcode: Optional[str] = "NOT_DETECTED"
    existing_barcode_or_account: Optional[str] = None
    aadhaar_number: Optional[str] = "NOT_DETECTED"
    allocated_mobile_number: str
    sim_iccid: Optional[str] = "NOT_DETECTED"
    subscriber_status: SubscriberStatus = SubscriberStatus.INDIVIDUAL


class SubscriberPersonalDetails(BaseModel):
    first_name: Optional[str] = None
    middle_name: Optional[str] = None
    last_name: Optional[str] = None
    full_name: str
    father_or_husband_name: Optional[str] = "NOT_EXTRACTED"
    nationality: str = "INDIAN"
    gender: Gender = Gender.MALE
    dob: Optional[str] = "NOT_EXTRACTED"
    age: Optional[int] = None


class AddressDetails(BaseModel):
    house_or_flat: Optional[str] = "NOT_EXTRACTED"
    street_or_village: Optional[str] = "NOT_EXTRACTED"
    locality_or_tehsil: Optional[str] = "NOT_EXTRACTED"
    city_or_district: Optional[str] = "NOT_EXTRACTED"
    state: Optional[str] = "NOT_EXTRACTED"
    pin_code: Optional[str] = "NOT_EXTRACTED"
    alternate_contact_no: Optional[str] = None


class IdentityAndAddressProof(BaseModel):
    photo_id_type: str = "AADHAAR CARD"
    photo_id_number: Optional[str] = "NOT_DETECTED"
    photo_id_issue_date: Optional[str] = None
    photo_id_place: Optional[str] = None
    photo_id_authority: Optional[str] = "UIDAI"
    address_proof_type: str = "AADHAAR CARD"
    address_proof_number: Optional[str] = "NOT_DETECTED"
    address_proof_issue_date: Optional[str] = None
    address_proof_authority: Optional[str] = "UIDAI"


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
    poi_poa: IdentityAndAddressProof
    evidence: VisualEvidence
    audit: AuditVerification
    extraction_timestamp: str
    processing_time_ms: float
    pipeline_telemetry: Optional[Dict[str, Any]] = None
