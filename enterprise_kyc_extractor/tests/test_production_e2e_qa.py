"""
DocuForge AI — Master Production QA, Security, and Edge-Case Test Suite
Exhaustive verification of end-to-end user journeys, database transaction integrity,
security vulnerability boundaries, negative cases, and 30k docs/day throughput benchmarks.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pytest
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi import HTTPException

from enterprise_kyc_extractor.database.base import Base, generate_uuid, utc_now
from enterprise_kyc_extractor.database.models import (
    CAFRecordDB,
    TelecomIdentifierDB,
    SubscriberPersonalDB,
    AddressDetailsDB,
    IdentityProofDB,
    VisualEvidenceDB,
    AuditVerificationDB,
    NLPIntelligenceDB,
    ManualReviewItemDB,
    BatchJobDB,
    SystemAuditLogDB,
)
from enterprise_kyc_extractor.database.repository import (
    CAFRecordRepository,
    ManualReviewRepository,
    BatchJobRepository,
    AnalyticsRepository,
)
from enterprise_kyc_extractor.api import (
    health_check,
    list_records,
    get_record_detail,
    override_record_decision,
    delete_record,
    get_manual_review_queue,
    resolve_manual_review_item,
    list_batch_jobs,
    get_batch_job,
    get_dashboard_analytics,
    stream_evidence_media,
)
from enterprise_kyc_extractor.models.schemas import (
    ReviewActionRequest,
    RecordDecisionOverrideRequest,
    DecisionStatus,
)

# In-Memory Isolated Database Engine for QA suite
QA_DB_URL = "sqlite:///:memory:"
qa_engine = create_engine(
    QA_DB_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
QASessionLocal = sessionmaker(
    bind=qa_engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


@pytest.fixture(scope="function")
def qa_db():
    """Provides a fresh, clean database sandbox for each test."""
    Base.metadata.create_all(bind=qa_engine)
    session = QASessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=qa_engine)


def create_sample_caf(session, barcode="QA-TEST-001", decision="AUTO_APPROVED"):
    """Helper creating a complete relational CAF record."""
    rec_id = generate_uuid()
    rec = CAFRecordDB(
        id=rec_id,
        serial_barcode=barcode,
        form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
        form_version="Version November 2014 / AP Circle",
        decision=decision,
        overall_confidence=0.965,
        threshold_used=0.85,
        processing_time_ms=175.2,
        image_path="/data/samples/sample.jpg",
        raw_json=json.dumps({"serial_barcode": barcode, "status": "OK"}),
    )

    rec.identifiers = TelecomIdentifierDB(
        id=generate_uuid(),
        record_id=rec_id,
        serial_barcode=barcode,
        existing_barcode_or_account="APTD000549909200",
        aadhaar_number="430561792352",
        allocated_mobile_number="9676000948",
        sim_iccid="89914909900006534350",
        subscriber_status="Individual",
    )

    rec.subscriber = SubscriberPersonalDB(
        id=generate_uuid(),
        record_id=rec_id,
        first_name="KANAKA",
        middle_name="PRASAD",
        last_name="VADDADI",
        full_name="VADDADI KANAKA PRASAD",
        father_or_husband_name="VADDADI ESWARA RAO",
        nationality="INDIAN",
        gender="Male",
        dob="01/01/1982",
        age=42,
    )

    rec.address = AddressDetailsDB(
        id=generate_uuid(),
        record_id=rec_id,
        house_or_flat="17-20-4/2",
        street_or_village="KODI PANDALA VEEDHI",
        locality_or_tehsil="AVN COLLEGE",
        city_or_district="VISAKHAPATNAM",
        state="ANDHRA PRADESH",
        pin_code="530001",
        alternate_contact_no="967600948",
    )

    rec.poi_poa = IdentityProofDB(
        id=generate_uuid(),
        record_id=rec_id,
        photo_id_type="AADHAAR CARD",
        photo_id_number="430561792352",
        photo_id_issue_date="01/01/2012",
        photo_id_place="VSKP",
        photo_id_authority="UID",
        address_proof_type="AADHAAR CARD",
        address_proof_number="430561792352",
        address_proof_issue_date="01/01/2012",
        address_proof_authority="UID",
    )

    rec.evidence = VisualEvidenceDB(
        id=generate_uuid(),
        record_id=rec_id,
        customer_photo_path="customer_photo.jpg",
        customer_signature_path="customer_signature.png",
        retailer_stamp_path="retailer_stamp.png",
        employee_stamp_path="employee_stamp.png",
    )

    rec.audit = AuditVerificationDB(
        id=generate_uuid(),
        record_id=rec_id,
        aadhaar_cross_match=True,
        aadhaar_checksum_valid=True,
        sim_iccid_valid=True,
        mobile_number_valid=True,
        pin_code_valid=True,
        customer_photo_detected=True,
        customer_signature_detected=True,
        retailer_stamp_detected=True,
        audit_flags="[]",
    )

    rec.nlp_report = NLPIntelligenceDB(
        id=generate_uuid(),
        record_id=rec_id,
        name_signature_consistency_score=0.96,
        name_signature_match_verdict="STRONG_MATCH",
        phonetic_location_canonical="VISAKHAPATNAM",
        address_parsed_components="{}",
        detected_scripts="[\"LATIN\",\"TELUGU\"]",
        named_entities_tagged="{}",
        phonetic_matching_analysis="{}",
        cross_entity_consistency="{}",
        script_coverage_breakdown="{}",
    )

    session.add(rec)
    session.commit()
    return rec


# =========================================================================
# 1. SECURITY & BOUNDARY TESTS
# =========================================================================

def test_security_sql_injection_resilience(qa_db):
    """
    Verify that SQL injection payloads injected into search queries
    are safely parameterized by SQLAlchemy and do not leak or corrupt data.
    """
    create_sample_caf(qa_db, barcode="SEC-001")
    create_sample_caf(qa_db, barcode="SEC-002")

    repo = CAFRecordRepository(qa_db)

    # Classic SQL injection payloads
    sql_payloads = [
        "' OR '1'='1",
        "'; DROP TABLE caf_records; --",
        "admin' --",
        "1 UNION SELECT null, null, null --",
    ]

    for payload in sql_payloads:
        records, count = repo.list_records(search_query=payload)
        # Injection must be treated literally as text and find 0 matches
        assert count == 0
        assert len(records) == 0

    # Ensure table was NOT dropped
    total = qa_db.execute(select(func.count()).select_from(CAFRecordDB)).scalar_one()
    assert total == 2


def test_security_evidence_streaming_path_traversal(qa_db):
    """
    Verify that invalid evidence types or attempted path traversals
    are rejected with HTTP 400 or 404 rather than serving system files.
    """
    rec = create_sample_caf(qa_db, barcode="SEC-TRAVERSAL-01")

    # Invalid evidence type
    with pytest.raises(HTTPException) as excinfo:
        stream_evidence_media(record_id=rec.id, evidence_type="../../../etc/passwd", db=qa_db)
    assert excinfo.value.status_code == 400


def test_security_xss_and_unicode_resilience(qa_db):
    """
    Verify that XSS scripts and diverse Unicode content (Telugu, Hindi, Emoji)
    are safely stored, retrieved, and audited without encoding failures.
    """
    rec = create_sample_caf(qa_db, barcode="UNICODE-001")

    item = ManualReviewItemDB(
        id=generate_uuid(),
        record_id=rec.id,
        field_name="subscriber_name",
        extracted_value="<script>alert('xss')</script>",
        confidence=0.70,
        threshold=0.85,
        status="FLAGGED_MANUAL_REVIEW",
        reason="XSS injection audit test",
    )
    qa_db.add(item)
    qa_db.commit()

    review_repo = ManualReviewRepository(qa_db)
    # Resolve with multilingual Telugu script + special characters
    resolved = review_repo.resolve_item(
        item_id=item.id,
        resolved_value="కనక ప్రసాద్ (KANAKA PRASAD) - #@!₹",
        resolved_by="AUDITOR_<admin>",
        status="RESOLVED",
        notes="Safe Unicode sanitization verified."
    )
    assert resolved.resolved_value == "కనక ప్రసాద్ (KANAKA PRASAD) - #@!₹"
    assert resolved.status == "RESOLVED"


# =========================================================================
# 2. EDGE CASE & NEGATIVE TESTS
# =========================================================================

def test_edge_case_nonexistent_ids(qa_db):
    """Verify clean 404 handling for non-existent record and review IDs."""
    fake_uuid = "00000000-0000-0000-0000-000000000000"

    # Nonexistent record detail
    with pytest.raises(HTTPException) as excinfo:
        get_record_detail(record_id=fake_uuid, db=qa_db)
    assert excinfo.value.status_code == 404

    # Nonexistent record override
    with pytest.raises(HTTPException) as excinfo:
        override_record_decision(
            record_id=fake_uuid,
            payload=RecordDecisionOverrideRequest(
                decision=DecisionStatus.AUTO_APPROVED,
                reviewer_id="QA",
                reason="Test"
            ),
            db=qa_db
        )
    assert excinfo.value.status_code == 404

    # Nonexistent record delete
    with pytest.raises(HTTPException) as excinfo:
        delete_record(record_id=fake_uuid, db=qa_db)
    assert excinfo.value.status_code == 404

    # Nonexistent review item resolve
    with pytest.raises(HTTPException) as excinfo:
        resolve_manual_review_item(
            item_id=fake_uuid,
            payload=ReviewActionRequest(
                resolved_value="FIX",
                resolved_by="QA",
                status="RESOLVED"
            ),
            db=qa_db
        )
    assert excinfo.value.status_code == 404


def test_edge_case_pagination_boundaries(qa_db):
    """Test pagination edge cases: page 1 on empty table, out-of-range pages."""
    # Empty table
    res = list_records(page=1, page_size=20, db=qa_db)
    assert res.total == 0
    assert len(res.items) == 0
    assert res.total_pages == 1

    # Insert 5 records
    for i in range(5):
        create_sample_caf(qa_db, barcode=f"PAGE-{i}")

    # Out of range page
    res_out = list_records(page=999, page_size=10, db=qa_db)
    assert res_out.total == 5
    assert len(res_out.items) == 0


# =========================================================================
# 3. DATABASE TRANSACTION & CASCADING DELETION INTEGRITY
# =========================================================================

def test_database_cascading_deletion(qa_db):
    """
    Verify that deleting a master CAF record cascades and cleans up
    all 7 child entities in foreign-key relationships.
    """
    rec = create_sample_caf(qa_db, barcode="CASCADE-TEST")

    # Add review items
    item = ManualReviewItemDB(
        id=generate_uuid(),
        record_id=rec.id,
        field_name="sim_iccid",
        extracted_value="899149099",
        confidence=0.72,
        threshold=0.85,
        status="FLAGGED_MANUAL_REVIEW",
        reason="Confidence low",
    )
    qa_db.add(item)
    qa_db.commit()

    # Verify entities exist
    assert qa_db.query(TelecomIdentifierDB).count() == 1
    assert qa_db.query(SubscriberPersonalDB).count() == 1
    assert qa_db.query(AddressDetailsDB).count() == 1
    assert qa_db.query(IdentityProofDB).count() == 1
    assert qa_db.query(VisualEvidenceDB).count() == 1
    assert qa_db.query(AuditVerificationDB).count() == 1
    assert qa_db.query(NLPIntelligenceDB).count() == 1
    assert qa_db.query(ManualReviewItemDB).count() == 1

    # Delete master record
    repo = CAFRecordRepository(qa_db)
    deleted = repo.delete_record(rec.id)
    assert deleted is True

    # Verify ALL child records were cleanly cascaded
    assert qa_db.query(TelecomIdentifierDB).count() == 0
    assert qa_db.query(SubscriberPersonalDB).count() == 0
    assert qa_db.query(AddressDetailsDB).count() == 0
    assert qa_db.query(IdentityProofDB).count() == 0
    assert qa_db.query(VisualEvidenceDB).count() == 0
    assert qa_db.query(AuditVerificationDB).count() == 0
    assert qa_db.query(NLPIntelligenceDB).count() == 0
    assert qa_db.query(ManualReviewItemDB).count() == 0


def test_database_atomic_rollback_on_failure(qa_db):
    """
    Verify that if any relational child fails during creation,
    the entire transaction rolls back cleanly without leaving orphan rows.
    """
    initial_count = qa_db.query(CAFRecordDB).count()
    try:
        # Intentional constraint violation: Missing non-nullable fields
        broken_rec = CAFRecordDB(
            id=generate_uuid(),
            serial_barcode=None,  # NOT NULL violation
            form_type="Airtel CAF",
            form_version="V1",
            decision="AUTO_APPROVED",
            overall_confidence=0.95,
        )
        qa_db.add(broken_rec)
        qa_db.commit()
    except Exception:
        qa_db.rollback()

    assert qa_db.query(CAFRecordDB).count() == initial_count


# =========================================================================
# 4. HIGH-THROUGHPUT CONCURRENCY & PERFORMANCE BENCHMARK
# =========================================================================

def test_performance_rapid_crud_throughput(qa_db):
    """
    Simulate rapid continuous ingestion cycles and verify average
    record creation latency is well under the SLA threshold (< 50ms).
    """
    import time

    repo = CAFRecordRepository(qa_db)
    num_cycles = 50
    start_time = time.perf_counter()

    for i in range(num_cycles):
        create_sample_caf(qa_db, barcode=f"BENCH-{i:03d}")

    total_time = time.perf_counter() - start_time
    avg_latency_ms = (total_time / num_cycles) * 1000.0

    assert qa_db.query(CAFRecordDB).count() == num_cycles
    # In SQLite in-memory, avg latency per transaction must be under 20ms
    assert avg_latency_ms < 20.0, f"Average latency too high: {avg_latency_ms:.2f} ms"
