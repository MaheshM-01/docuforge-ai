"""
Universal AI Document Intelligence Platform — Classification Domain Models
Defines Pydantic v2 schemas for document classes, page categories, classification confidence,
and multi-document packet separation.
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict


class DocumentClass(str, Enum):
    AADHAAR_CARD = "aadhaar_card"
    PAN_CARD = "pan_card"
    PASSPORT = "passport"
    DRIVING_LICENCE = "driving_licence"
    BANK_STATEMENT = "bank_statement"
    INVOICE = "invoice"
    RECEIPT = "receipt"
    APPLICATION_FORM = "application_form"          # CAF, CRF, account opening
    AGREEMENT_CONTRACT = "agreement_contract"      # Leases, contracts, agreements
    EDUCATIONAL_CERTIFICATE = "educational_certificate"  # Marksheets, degrees
    MEDICAL_DOCUMENT = "medical_document"          # Prescriptions, discharge summaries
    BUSINESS_DOCUMENT = "business_document"        # Registration, MOA, COI, GST certificate
    RESUME = "resume"                              # Resume, Curriculum Vitae, CV
    VOTER_ID = "voter_id"                          # Election commission voter ID
    AIRTEL_CAF = "airtel_caf"                      # Bharti Airtel Customer Acquisition Form
    UNKNOWN_UNSUPPORTED = "unknown_unsupported"    # Unrecognized or out-of-domain


class PageClass(str, Enum):
    IDENTITY_DOCUMENT = "identity_document"        # Aadhaar, PAN, Passport, DL, Voter ID
    APPLICATION_FORM = "application_form"          # Form page with checkboxes, customer info
    TERMS_AND_CONDITIONS = "terms_and_conditions"  # Legal clauses, general terms
    TARIFF_PRICING = "tariff_pricing"              # Rate plans, plan details, pricing
    NOC = "noc"                                    # No Objection Certificate, company letterhead
    BANK_DETAILS = "bank_details"                  # Cheque, statement page, bank mandate
    SIGNATURE_PAGE = "signature_page"              # Signature and stamp acknowledgement page
    SUPPORTING_ATTACHMENT = "supporting_attachment"# ID copies, address proof, bill copy
    INVOICE_DETAILS = "invoice_details"            # Line items, tax summary, amounts
    UNKNOWN_PAGE = "unknown_page"                  # Cannot be categorized


class ClassifierTier(str, Enum):
    TIER_1_RULE = "tier_1_rule"                    # Deterministic keyword / regex / heuristic
    TIER_2_ML = "tier_2_ml"                        # TF-IDF + Calibrated Linear Classifier
    TIER_3_LAYOUT_VL = "tier_3_layout_vl"          # Layout-aware / VLM Fallback
    FALLBACK = "fallback"                          # Default fallback to UNKNOWN


class ClassCandidate(BaseModel):
    """Alternative candidate prediction with confidence score."""
    candidate_class: str = Field(..., description="Document or Page class string")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    evidence: List[str] = Field(default_factory=list, description="Keywords or features that matched")


class PageClassificationResult(BaseModel):
    """Classification outcome for a single page."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., description="1-based page index")
    predicted_page_class: PageClass = Field(..., description="Categorization of this specific page")
    predicted_document_class: DocumentClass = Field(..., description="Inferred document family")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    tier_used: ClassifierTier = Field(..., description="Which classification tier made the decision")
    top_candidates: List[ClassCandidate] = Field(default_factory=list, description="Top candidate classes")
    reason: str = Field(default="", description="Human-readable explanation of the classification")
    matched_keywords: List[str] = Field(default_factory=list, description="Keywords detected on this page")
    extracted_patterns: Dict[str, str] = Field(
        default_factory=dict,
        description="Detected regex patterns (e.g. pan_number, uidai_pattern, passport_code)"
    )
    has_signature_stamp_hint: bool = Field(
        default=False,
        description="Whether page visual/text patterns hint at signature or stamp presence"
    )


class DocumentGroup(BaseModel):
    """A logical document packet partitioned from a multi-page upload."""
    packet_id: str = Field(..., description="Unique identifier for this packet e.g. pkt_1")
    document_class: DocumentClass = Field(..., description="Identified document class of this envelope")
    page_start: int = Field(..., description="First page index (1-based, inclusive)")
    page_end: int = Field(..., description="Last page index (1-based, inclusive)")
    page_numbers: List[int] = Field(..., description="Ordered list of page numbers belonging to this group")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Aggregated confidence score")
    packet_type_reason: str = Field(default="", description="Reason for grouping these pages")


class PacketSeparationResult(BaseModel):
    """Result of multi-document boundary and transition analysis."""
    is_multi_document: bool = Field(..., description="True if input contains multiple distinct documents")
    total_pages: int = Field(..., description="Total pages analyzed")
    transition_points: List[int] = Field(
        default_factory=list,
        description="Page indices where document boundaries occurred"
    )
    packets: List[DocumentGroup] = Field(default_factory=list, description="Separated document envelopes")


class ClassificationResult(BaseModel):
    """Consolidated classification output for an entire ingested document."""
    document_id: str = Field(..., description="Document ID corresponding to ingestion result")
    overall_document_class: DocumentClass = Field(..., description="Primary document class")
    overall_confidence: float = Field(..., ge=0.0, le=1.0, description="Combined confidence score")
    primary_tier: ClassifierTier = Field(..., description="Primary engine tier utilized")
    page_classifications: List[PageClassificationResult] = Field(
        default_factory=list,
        description="Page-by-page classification breakdown"
    )
    packet_separation: PacketSeparationResult = Field(..., description="Multi-document grouping output")
    requires_manual_review: bool = Field(
        default=False,
        description="Flagged True if confidence is below threshold (< 0.70) or ambiguous"
    )
    review_reasons: List[str] = Field(default_factory=list, description="Why manual review was flagged")
    processing_latency_ms: float = Field(default=0.0, description="Classification runtime in milliseconds")
