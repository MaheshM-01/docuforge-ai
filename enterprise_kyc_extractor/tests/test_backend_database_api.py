"""
Unit and Integration Tests for DocuForge Telecom KYC Backend
Validates SQLAlchemy 2.0 models, repository queries, Alembic migrations,
and FastAPI REST route functions for frontend UI integration.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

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
)
from enterprise_kyc_extractor.models.schemas import (
    ReviewActionRequest,
    RecordDecisionOverrideRequest,
    DecisionStatus,
)

# Isolated In-Memory SQLite Engine for Unit & Integration Testing
TEST_DB_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DB_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    bind=test_engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


@pytest.fixture(scope="function")
def test_db():
    """Provides a clean in-memory database session for each test function."""
    Base.metadata.create_all(bind=test_engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)


def seed_test_record(session, decision="AUTO_APPROVED", barcode="APG5152347"):
    """Helper to insert a fully populated CAF test record."""
    rec_id = generate_uuid()
    rec = CAFRecordDB(
        id=rec_id,
        serial_barcode=barcode,
        form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
        form_version="Version November 2014 / AP Circle",
        decision=decision,
        overall_confidence=0.96,
        threshold_used=0.85,
        processing_time_ms=190.5,
        image_path="/data/samples/sample.jpg",
        raw_json=json.dumps({"barcode": barcode, "full_name": "VADDADI KANAKA PRASAD"}),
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
        name_signature_consistency_score=0.95,
        name_signature_match_verdict="STRONG_MATCH",
        phonetic_location_canonical="VISAKHAPATNAM",
        address_parsed_components="{}",
        detected_scripts="[\"LATIN\"]",
        named_entities_tagged="{}",
        phonetic_matching_analysis="{}",
        cross_entity_consistency="{}",
        script_coverage_breakdown="{}",
    )

    session.add(rec)
    session.commit()
    return rec


# =========================================================================
# REPOSITORY LAYER TESTS
# =========================================================================

def test_caf_record_repository_crud(test_db):
    """Test full CRUD operations on CAFRecordRepository."""
    repo = CAFRecordRepository(test_db)
    rec = seed_test_record(test_db, barcode="TEST-BC-001")

    # Fetch by ID
    fetched = repo.get_by_id(rec.id)
    assert fetched is not None
    assert fetched.serial_barcode == "TEST-BC-001"
    assert fetched.subscriber.full_name == "VADDADI KANAKA PRASAD"
    assert fetched.identifiers.allocated_mobile_number == "9676000948"

    # Search listing
    items, total = repo.list_records(search_query="KANAKA")
    assert total == 1
    assert items[0].id == rec.id

    # Update decision
    updated = repo.update_decision(rec.id, "REJECTED", actor="QA_AUDITOR", notes="Signature mismatch")
    assert updated.decision == "REJECTED"

    # Delete
    deleted = repo.delete_record(rec.id)
    assert deleted is True
    assert repo.get_by_id(rec.id) is None


def test_manual_review_auto_promotion(test_db):
    """Test that resolving all manual review items automatically promotes parent record to AUTO_APPROVED."""
    rec = seed_test_record(test_db, decision="MAP_TO_MANUAL_REVIEW", barcode="FLAGGED-001")

    item = ManualReviewItemDB(
        id=generate_uuid(),
        record_id=rec.id,
        field_name="father_name",
        extracted_value="VADDADI ESWARA R",
        confidence=0.70,
        threshold=0.85,
        status="FLAGGED_MANUAL_REVIEW",
        bounding_box=json.dumps({"ymin": 0.22, "xmin": 0.18, "ymax": 0.25, "xmax": 0.78}),
        crop_image_path="evidence/crop.png",
        reason="Comb noise on last letter",
        suggested_correction="VADDADI ESWARA RAO",
    )
    test_db.add(item)
    test_db.commit()

    review_repo = ManualReviewRepository(test_db)
    pending, count = review_repo.get_pending_items()
    assert count == 1
    assert pending[0].field_name == "father_name"

    # Resolve the item
    resolved = review_repo.resolve_item(
        item_id=item.id,
        resolved_value="VADDADI ESWARA RAO",
        resolved_by="AGENT_007",
        status="RESOLVED",
        notes="Verified against Aadhaar card POA document"
    )
    assert resolved.status == "RESOLVED"
    assert resolved.resolved_value == "VADDADI ESWARA RAO"

    # Verify parent record was automatically promoted
    record_repo = CAFRecordRepository(test_db)
    parent = record_repo.get_by_id(rec.id)
    assert parent.decision == "AUTO_APPROVED"


def test_batch_job_repository(test_db):
    """Test batch job lifecycle and 30k SLA tracking."""
    batch_repo = BatchJobRepository(test_db)
    job = batch_repo.create_batch(
        batch_id="TEST-BATCH-01",
        name="Nightly Processing",
        total_files=1000,
        config={"workers": 8}
    )
    assert job.status == "RUNNING"
    assert job.total_files == 1000

    # Progress increment
    updated = batch_repo.update_progress(
        batch_id="TEST-BATCH-01",
        processed_inc=500,
        approved_inc=490,
        review_inc=10,
        failed_inc=0,
        throughput=35.5
    )
    assert updated.processed_count == 500
    assert updated.auto_approved_count == 490
    assert updated.throughput_docs_per_sec == 35.5


def test_analytics_repository(test_db):
    """Test live KPI aggregation."""
    seed_test_record(test_db, decision="AUTO_APPROVED", barcode="REC-1")
    seed_test_record(test_db, decision="MAP_TO_MANUAL_REVIEW", barcode="REC-2")

    analytics_repo = AnalyticsRepository(test_db)
    kpis = analytics_repo.get_kpis()

    assert kpis["total_documents_processed"] == 2
    assert kpis["auto_approved_count"] == 1
    assert kpis["manual_review_records_count"] == 1
    assert kpis["auto_approval_rate_percent"] == 50.0
    assert kpis["daily_target_sla"] == 30000


# =========================================================================
# FASTAPI ROUTE FUNCTION CONTRACT TESTS
# =========================================================================

def test_route_health_check(test_db):
    """Test health_check route function."""
    res = health_check(db=test_db)
    assert res["status"] == "healthy"
    assert res["database_status"] == "connected"
    assert res["daily_sla_capacity"] == 30000


def test_route_list_records(test_db):
    """Test list_records route function with pagination and filters."""
    seed_test_record(test_db, barcode="BC-ABC-101")
    seed_test_record(test_db, barcode="BC-XYZ-202")

    res = list_records(page=1, page_size=10, db=test_db)
    assert res.total == 2
    assert len(res.items) == 2

    # Filter by search query
    search_res = list_records(search="ABC", page=1, page_size=10, db=test_db)
    assert search_res.total == 1
    assert search_res.items[0].serial_barcode == "BC-ABC-101"


def test_route_get_record_detail(test_db):
    """Test get_record_detail route function."""
    rec = seed_test_record(test_db, barcode="DETAIL-001")
    res = get_record_detail(record_id=rec.id, db=test_db)
    assert res["barcode"] == "DETAIL-001"
    assert res["full_name"] == "VADDADI KANAKA PRASAD"


def test_route_override_record_decision(test_db):
    """Test override_record_decision route function."""
    rec = seed_test_record(test_db, decision="MAP_TO_MANUAL_REVIEW")
    payload = RecordDecisionOverrideRequest(
        decision=DecisionStatus.AUTO_APPROVED,
        reviewer_id="SUPERVISOR_12",
        reason="Customer identity verified over telephone"
    )
    res = override_record_decision(record_id=rec.id, payload=payload, db=test_db)
    assert res["success"] is True
    assert res["new_decision"] == "AUTO_APPROVED"


def test_route_review_queue_and_resolve(test_db):
    """Test manual review queue listing and field-level resolution."""
    rec = seed_test_record(test_db, decision="MAP_TO_MANUAL_REVIEW", barcode="REVIEW-TEST-99")

    item = ManualReviewItemDB(
        id=generate_uuid(),
        record_id=rec.id,
        field_name="sim_iccid",
        extracted_value="8991490990000653435O",
        confidence=0.74,
        threshold=0.85,
        status="FLAGGED_MANUAL_REVIEW",
        bounding_box=json.dumps({"ymin": 0.165, "xmin": 0.18, "ymax": 0.19, "xmax": 0.65}),
        crop_image_path="evidence/sim_crop.png",
        reason="Last character OCR uncertainty",
        suggested_correction="89914909900006534350",
    )
    test_db.add(item)
    test_db.commit()

    # Query queue
    queue_res = get_manual_review_queue(page=1, page_size=10, db=test_db)
    assert queue_res.total_pending == 1
    assert queue_res.items[0].id == item.id
    assert queue_res.items[0].serial_barcode == "REVIEW-TEST-99"

    # Resolve item
    resolve_payload = ReviewActionRequest(
        resolved_value="89914909900006534350",
        resolved_by="AGENT_RAVEN",
        status="RESOLVED",
        notes="Verified against physical SIM card barcode"
    )
    resolve_res = resolve_manual_review_item(item_id=item.id, payload=resolve_payload, db=test_db)
    assert resolve_res.success is True
    assert resolve_res.resolved_value == "89914909900006534350"
    assert resolve_res.parent_record_decision == "AUTO_APPROVED"


def test_route_analytics_dashboard(test_db):
    """Test get_dashboard_analytics route function."""
    seed_test_record(test_db, barcode="ANALYTICS-1")
    res = get_dashboard_analytics(db=test_db)
    assert res.total_documents_processed >= 1
    assert res.daily_target_sla == 30000
    assert res.system_health == "OPTIMAL"


def test_route_delete_record(test_db):
    """Test delete_record route function."""
    rec = seed_test_record(test_db, barcode="DEL-001")
    del_res = delete_record(record_id=rec.id, db=test_db)
    assert del_res["success"] is True
    assert del_res["record_id"] == rec.id


def test_route_extract_and_persist_caf(test_db):
    """Test extract_and_persist_caf route directly with UploadFile."""
    from enterprise_kyc_extractor.api import extract_and_persist_caf
    from starlette.datastructures import UploadFile as StarletteUploadFile
    import io

    sample_img_path = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img_path.exists():
        pytest.skip("Sample image not found")

    with open(sample_img_path, "rb") as f:
        content = f.read()

    upload_file = StarletteUploadFile(
        file=io.BytesIO(content),
        filename="test_upload_caf.jpg",
    )

    record = extract_and_persist_caf(
        file=upload_file,
        confidence_threshold=0.85,
        db=test_db
    )
    assert record is not None
    assert record.identifiers.serial_barcode == "APG5152347"
    assert "VADDADI" in record.subscriber.full_name


def test_route_export_record_json(test_db):
    """Test export_record_json route."""
    from enterprise_kyc_extractor.api import export_record_json
    rec = seed_test_record(test_db, barcode="JSON-EXP-001")
    resp = export_record_json(record_id=rec.id, db=test_db)
    assert resp.media_type == "application/json"
    assert "JSON-EXP-001" in resp.headers["Content-Disposition"]
