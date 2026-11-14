"""
DocuForge Enterprise Telecom KYC - Relational Database Models (SQLAlchemy 2.0)
Production-grade relational schema with high-cardinality indexing, cascading deletes,
and relational mappings for frontend consumption and automated 30k docs/day auditing.
"""

from datetime import datetime
from typing import List, Optional
from sqlalchemy import (
    String,
    Float,
    Integer,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
    Index,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from enterprise_kyc_extractor.database.base import Base, TimestampMixin, generate_uuid, utc_now


class CAFRecordDB(Base, TimestampMixin):
    """
    Master KYC Record table representing a processed Customer Acquisition Form (CAF).
    """
    __tablename__ = "caf_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    serial_barcode: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    form_type: Mapped[str] = mapped_column(String(128), default="Airtel Prepaid Customer Acquisition Form (CAF)")
    form_version: Mapped[str] = mapped_column(String(128), default="Version November 2014 / AP Circle")
    decision: Mapped[str] = mapped_column(String(32), index=True, nullable=False)  # AUTO_APPROVED | MAP_TO_MANUAL_REVIEW | REJECTED
    overall_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, default=0.85)
    processing_time_ms: Mapped[float] = mapped_column(Float, default=0.0)
    image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    raw_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 1-to-1 Relationships
    identifiers: Mapped["TelecomIdentifierDB"] = relationship(
        "TelecomIdentifierDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    subscriber: Mapped["SubscriberPersonalDB"] = relationship(
        "SubscriberPersonalDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    address: Mapped["AddressDetailsDB"] = relationship(
        "AddressDetailsDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    poi_poa: Mapped["IdentityProofDB"] = relationship(
        "IdentityProofDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    evidence: Mapped["VisualEvidenceDB"] = relationship(
        "VisualEvidenceDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    audit: Mapped["AuditVerificationDB"] = relationship(
        "AuditVerificationDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )
    nlp_report: Mapped["NLPIntelligenceDB"] = relationship(
        "NLPIntelligenceDB",
        back_populates="record",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="joined"
    )

    # 1-to-Many Relationships
    review_items: Mapped[List["ManualReviewItemDB"]] = relationship(
        "ManualReviewItemDB",
        back_populates="record",
        cascade="all, delete-orphan",
        lazy="selectin"
    )

    __table_args__ = (
        Index("idx_caf_decision_created", "decision", "created_at"),
        Index("idx_caf_barcode_created", "serial_barcode", "created_at"),
    )


class TelecomIdentifierDB(Base):
    """Stores telecom-specific numbers, barcodes, SIM ICCID, and subscriber category."""
    __tablename__ = "telecom_identifiers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    serial_barcode: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    existing_barcode_or_account: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    aadhaar_number: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    allocated_mobile_number: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    sim_iccid: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    subscriber_status: Mapped[str] = mapped_column(String(32), default="Individual", nullable=False)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="identifiers")


class SubscriberPersonalDB(Base):
    """Personal subscriber demographics and lineage."""
    __tablename__ = "subscriber_personal"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    first_name: Mapped[str] = mapped_column(String(64), nullable=False)
    middle_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    last_name: Mapped[str] = mapped_column(String(64), nullable=False)
    full_name: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    father_or_husband_name: Mapped[str] = mapped_column(String(128), nullable=False)
    nationality: Mapped[str] = mapped_column(String(32), default="INDIAN", nullable=False)
    gender: Mapped[str] = mapped_column(String(16), default="Male", nullable=False)
    dob: Mapped[str] = mapped_column(String(16), nullable=False)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="subscriber")


class AddressDetailsDB(Base):
    """Address of the subscriber as filled on CAF form."""
    __tablename__ = "address_details"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    house_or_flat: Mapped[str] = mapped_column(String(128), nullable=False)
    street_or_village: Mapped[str] = mapped_column(String(256), nullable=False)
    locality_or_tehsil: Mapped[str] = mapped_column(String(256), nullable=False)
    city_or_district: Mapped[str] = mapped_column(String(128), nullable=False)
    state: Mapped[str] = mapped_column(String(64), nullable=False)
    pin_code: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    alternate_contact_no: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="address")


class IdentityProofDB(Base):
    """Proof of Identity (POI) and Proof of Address (POA) metadata."""
    __tablename__ = "identity_proofs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    photo_id_type: Mapped[str] = mapped_column(String(64), default="AADHAAR CARD", nullable=False)
    photo_id_number: Mapped[str] = mapped_column(String(32), nullable=False)
    photo_id_issue_date: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    photo_id_place: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    photo_id_authority: Mapped[Optional[str]] = mapped_column(String(64), default="UID", nullable=True)
    address_proof_type: Mapped[str] = mapped_column(String(64), default="AADHAAR CARD", nullable=False)
    address_proof_number: Mapped[str] = mapped_column(String(32), nullable=False)
    address_proof_issue_date: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    address_proof_authority: Mapped[Optional[str]] = mapped_column(String(64), default="UID", nullable=True)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="poi_poa")


class VisualEvidenceDB(Base):
    """File paths or object storage keys to cropped biometric/audit evidence."""
    __tablename__ = "visual_evidence"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    customer_photo_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    customer_signature_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    retailer_stamp_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    employee_stamp_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="evidence")


class AuditVerificationDB(Base):
    """Compliance verification check flags & audit findings."""
    __tablename__ = "audit_verifications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    aadhaar_cross_match: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    aadhaar_checksum_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    sim_iccid_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    mobile_number_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    pin_code_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    customer_photo_detected: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    customer_signature_detected: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    retailer_stamp_detected: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    audit_flags: Mapped[str] = mapped_column(Text, default="[]", nullable=False)  # JSON-serialized list

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="audit")


class NLPIntelligenceDB(Base):
    """Deep NLP analysis of scripts, NER tokens, and phonetic matches."""
    __tablename__ = "nlp_intelligence_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False
    )
    name_signature_consistency_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    name_signature_match_verdict: Mapped[str] = mapped_column(String(255), default="STRONG_MATCH", nullable=False)
    phonetic_location_canonical: Mapped[str] = mapped_column(String(128), default="VISAKHAPATNAM", nullable=False)
    address_parsed_components: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    detected_scripts: Mapped[str] = mapped_column(Text, default="[]", nullable=False)  # JSON
    named_entities_tagged: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    phonetic_matching_analysis: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    cross_entity_consistency: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    script_coverage_breakdown: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="nlp_report")


class ManualReviewItemDB(Base):
    """
    Human-In-The-Loop (HITL) review queue item.
    Represents an extracted field that was flagged due to low confidence or OCR failure.
    """
    __tablename__ = "manual_review_items"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    record_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("caf_records.id", ondelete="CASCADE"),
        index=True,
        nullable=False
    )
    field_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    extracted_value: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, default=0.85, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        default="FLAGGED_MANUAL_REVIEW",
        index=True,
        nullable=False
    )  # FLAGGED_MANUAL_REVIEW | RESOLVED | REJECTED | AUTO_CORRECTED
    bounding_box: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON: {ymin, xmin, ymax, xmax}
    crop_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    reason: Mapped[str] = mapped_column(String(512), nullable=False)
    suggested_correction: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    resolved_value: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, nullable=False, index=True)

    record: Mapped["CAFRecordDB"] = relationship("CAFRecordDB", back_populates="review_items")

    __table_args__ = (
        Index("idx_review_status_field", "status", "field_name"),
    )


class BatchJobDB(Base):
    """
    Batch processing tracking entity for 30,000 docs/day enterprise ingestion SLA.
    """
    __tablename__ = "batch_jobs"

    batch_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        default="PENDING",
        index=True,
        nullable=False
    )  # PENDING | RUNNING | COMPLETED | FAILED | CANCELLED
    total_files: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    auto_approved_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    manual_review_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    throughput_docs_per_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    config_params: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    error_summary: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, nullable=False, index=True)


class SystemAuditLogDB(Base):
    """Immutable audit trail for compliance, forensic tracing, and security."""
    __tablename__ = "system_audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    action: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    entity_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(64), default="SYSTEM", nullable=False)
    details: Mapped[str] = mapped_column(Text, default="{}", nullable=False)  # JSON
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, nullable=False, index=True)
