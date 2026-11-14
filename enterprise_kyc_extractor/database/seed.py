"""
DocuForge Enterprise Telecom KYC - Database Seeder
Seeds initial enterprise dataset: auto-approved records, manual review queue items,
and batch tracking jobs for frontend UI development and integration testing.
"""

try:
    from enterprise_kyc_extractor import _bootstrap
except ImportError:
    import _bootstrap

from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from sqlalchemy.orm import Session

from enterprise_kyc_extractor.database.base import generate_uuid, utc_now
from enterprise_kyc_extractor.database.connection import SessionLocal, init_db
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
from enterprise_kyc_extractor.parser import AirtelCAFParser

logger = logging.getLogger("DocuForge.Seeder")


def seed_database(force: bool = False) -> None:
    """Populates database with real parsed CAF record and sample review queue data."""
    init_db()
    session: Session = SessionLocal()

    try:
        existing_records = session.query(CAFRecordDB).count()
        if existing_records > 0 and not force:
            logger.info(f"Database already contains {existing_records} records. Skipping seed.")
            return

        if force:
            logger.info("Force seed requested: purging existing tables...")
            session.query(BatchJobDB).delete()
            session.query(CAFRecordDB).delete()
            session.commit()

        base_dir = Path(__file__).resolve().parent.parent
        sample_img = base_dir / "data" / "samples" / "airtel_caf_sample.jpg"

        if sample_img.exists():
            logger.info(f"Parsing real CAF image for database seed: {sample_img}")
            parser = AirtelCAFParser(evidence_dir=base_dir / "output" / "evidence")
            record = parser.parse(sample_img, confidence_threshold=0.85)

            # Persist Real CAF Record
            record_id_1 = generate_uuid()
            caf_1 = CAFRecordDB(
                id=record_id_1,
                serial_barcode=record.identifiers.serial_barcode,
                form_type=record.form_type,
                form_version=record.form_version,
                decision="AUTO_APPROVED",
                overall_confidence=record.overall_confidence,
                threshold_used=0.85,
                processing_time_ms=record.processing_time_ms,
                image_path=str(sample_img),
                raw_json=record.model_dump_json(),
                created_at=utc_now() - timedelta(hours=2),
                updated_at=utc_now() - timedelta(hours=2),
            )

            caf_1.identifiers = TelecomIdentifierDB(
                id=generate_uuid(),
                record_id=record_id_1,
                serial_barcode=record.identifiers.serial_barcode,
                existing_barcode_or_account=record.identifiers.existing_barcode_or_account,
                aadhaar_number=record.identifiers.aadhaar_number,
                allocated_mobile_number=record.identifiers.allocated_mobile_number,
                sim_iccid=record.identifiers.sim_iccid,
                subscriber_status="Individual",
            )

            caf_1.subscriber = SubscriberPersonalDB(
                id=generate_uuid(),
                record_id=record_id_1,
                first_name=record.subscriber.first_name,
                middle_name=record.subscriber.middle_name,
                last_name=record.subscriber.last_name,
                full_name=record.subscriber.full_name,
                father_or_husband_name=record.subscriber.father_or_husband_name,
                nationality="INDIAN",
                gender="Male",
                dob=record.subscriber.dob,
                age=record.subscriber.age,
            )

            caf_1.address = AddressDetailsDB(
                id=generate_uuid(),
                record_id=record_id_1,
                house_or_flat=record.address.house_or_flat,
                street_or_village=record.address.street_or_village,
                locality_or_tehsil=record.address.locality_or_tehsil,
                city_or_district=record.address.city_or_district,
                state=record.address.state,
                pin_code=record.address.pin_code,
                alternate_contact_no=record.address.alternate_contact_no,
            )

            caf_1.poi_poa = IdentityProofDB(
                id=generate_uuid(),
                record_id=record_id_1,
                photo_id_type=record.poi_poa.photo_id_type,
                photo_id_number=record.poi_poa.photo_id_number,
                photo_id_issue_date=record.poi_poa.photo_id_issue_date,
                photo_id_place=record.poi_poa.photo_id_place,
                photo_id_authority=record.poi_poa.photo_id_authority,
                address_proof_type=record.poi_poa.address_proof_type,
                address_proof_number=record.poi_poa.address_proof_number,
                address_proof_issue_date=record.poi_poa.address_proof_issue_date,
                address_proof_authority=record.poi_poa.address_proof_authority,
            )

            caf_1.evidence = VisualEvidenceDB(
                id=generate_uuid(),
                record_id=record_id_1,
                customer_photo_path=record.evidence.customer_photo_path,
                customer_signature_path=record.evidence.customer_signature_path,
                retailer_stamp_path=record.evidence.retailer_stamp_path,
                employee_stamp_path=record.evidence.employee_stamp_path,
            )

            caf_1.audit = AuditVerificationDB(
                id=generate_uuid(),
                record_id=record_id_1,
                aadhaar_cross_match=record.audit.aadhaar_cross_match,
                aadhaar_checksum_valid=record.audit.aadhaar_checksum_valid,
                sim_iccid_valid=record.audit.sim_iccid_valid,
                mobile_number_valid=record.audit.mobile_number_valid,
                pin_code_valid=record.audit.pin_code_valid,
                customer_photo_detected=record.audit.customer_photo_detected,
                customer_signature_detected=record.audit.customer_signature_detected,
                retailer_stamp_detected=record.audit.retailer_stamp_detected,
                audit_flags=json.dumps(record.audit.audit_flags),
            )

            nlp = record.nlp_intelligence
            caf_1.nlp_report = NLPIntelligenceDB(
                id=generate_uuid(),
                record_id=record_id_1,
                name_signature_consistency_score=nlp.name_signature_consistency_score,
                name_signature_match_verdict=nlp.name_signature_match_verdict,
                phonetic_location_canonical=nlp.phonetic_location_canonical,
                address_parsed_components=json.dumps(nlp.address_parsed_components),
                detected_scripts=json.dumps(nlp.detected_scripts),
                named_entities_tagged=json.dumps(nlp.named_entities_tagged or {}),
                phonetic_matching_analysis=json.dumps(nlp.phonetic_matching_analysis or {}),
                cross_entity_consistency=json.dumps(nlp.cross_entity_consistency or {}),
                script_coverage_breakdown=json.dumps(nlp.script_coverage_breakdown or {}),
            )

            session.add(caf_1)
            logger.info("Real CAF Record seeded successfully.")

        # Seed a Flagged Record for Human Review Queue Demonstration
        record_id_2 = generate_uuid()
        caf_2 = CAFRecordDB(
            id=record_id_2,
            serial_barcode="APG9988112",
            form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
            form_version="Version November 2014 / AP Circle",
            decision="MAP_TO_MANUAL_REVIEW",
            overall_confidence=0.74,
            threshold_used=0.85,
            processing_time_ms=185.4,
            image_path=str(sample_img) if sample_img.exists() else None,
            raw_json="{}",
            created_at=utc_now() - timedelta(minutes=45),
            updated_at=utc_now() - timedelta(minutes=45),
        )

        caf_2.identifiers = TelecomIdentifierDB(
            id=generate_uuid(),
            record_id=record_id_2,
            serial_barcode="APG9988112",
            existing_barcode_or_account="APTD000549909200",
            aadhaar_number="430561792352",
            allocated_mobile_number="9848022338",
            sim_iccid="89914909900006534350",
            subscriber_status="Individual",
        )

        caf_2.subscriber = SubscriberPersonalDB(
            id=generate_uuid(),
            record_id=record_id_2,
            first_name="RAMESH",
            middle_name=None,
            last_name="KUMAR",
            full_name="RAMESH KUMAR",
            father_or_husband_name="SURESH KUMAR",
            nationality="INDIAN",
            gender="Male",
            dob="15/08/1985",
            age=39,
        )

        caf_2.address = AddressDetailsDB(
            id=generate_uuid(),
            record_id=record_id_2,
            house_or_flat="12-4-56",
            street_or_village="Main Road",
            locality_or_tehsil="Gajuwaka",
            city_or_district="Visakhapatnam",
            state="Andhra Pradesh",
            pin_code="530026",
            alternate_contact_no="9848022339",
        )

        caf_2.poi_poa = IdentityProofDB(
            id=generate_uuid(),
            record_id=record_id_2,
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

        caf_2.evidence = VisualEvidenceDB(
            id=generate_uuid(),
            record_id=record_id_2,
            customer_photo_path="evidence/customer_photo.jpg",
            customer_signature_path="evidence/customer_signature.png",
            retailer_stamp_path="evidence/retailer_stamp.png",
            employee_stamp_path="evidence/employee_stamp.png",
        )

        caf_2.audit = AuditVerificationDB(
            id=generate_uuid(),
            record_id=record_id_2,
            aadhaar_cross_match=True,
            aadhaar_checksum_valid=True,
            sim_iccid_valid=True,
            mobile_number_valid=True,
            pin_code_valid=True,
            customer_photo_detected=True,
            customer_signature_detected=True,
            retailer_stamp_detected=True,
            audit_flags=json.dumps(["OCR_LOW_CONFIDENCE_COMB_BOX"]),
        )

        caf_2.nlp_report = NLPIntelligenceDB(
            id=generate_uuid(),
            record_id=record_id_2,
            name_signature_consistency_score=0.88,
            name_signature_match_verdict="STRONG_MATCH",
            phonetic_location_canonical="VISAKHAPATNAM",
            address_parsed_components=json.dumps({"city": "Visakhapatnam", "pin": "530026"}),
            detected_scripts=json.dumps(["ENGLISH", "TELUGU"]),
            named_entities_tagged=json.dumps({"PERSON": ["RAMESH KUMAR"], "GPE": ["Visakhapatnam"]}),
            phonetic_matching_analysis=json.dumps({"soundex_match": True}),
            cross_entity_consistency=json.dumps({"verdict": "CONSISTENT"}),
            script_coverage_breakdown=json.dumps({"ENGLISH": 0.90, "TELUGU": 0.10}),
        )

        # Flagged items in HITL Queue
        item_1 = ManualReviewItemDB(
            id=generate_uuid(),
            record_id=record_id_2,
            field_name="father_name",
            extracted_value="SURE$H KUMAR",
            confidence=0.68,
            threshold=0.85,
            status="FLAGGED_MANUAL_REVIEW",
            bounding_box=json.dumps({"ymin": 0.223, "xmin": 0.180, "ymax": 0.245, "xmax": 0.780}),
            crop_image_path="evidence/father_name_crop.png",
            reason="OCR comb box noise: non-alphabetic character detected ('$').",
            suggested_correction="SURESH KUMAR",
            created_at=utc_now() - timedelta(minutes=45),
        )

        item_2 = ManualReviewItemDB(
            id=generate_uuid(),
            record_id=record_id_2,
            field_name="allocated_mobile_number",
            extracted_value="9848O22338",
            confidence=0.72,
            threshold=0.85,
            status="FLAGGED_MANUAL_REVIEW",
            bounding_box=json.dumps({"ymin": 0.148, "xmin": 0.180, "ymax": 0.170, "xmax": 0.520}),
            crop_image_path="evidence/mobile_crop.png",
            reason="Ambiguous character 'O' detected instead of digit '0'.",
            suggested_correction="9848022338",
            created_at=utc_now() - timedelta(minutes=45),
        )

        caf_2.review_items = [item_1, item_2]
        session.add(caf_2)

        # Seed Sample Batch Jobs for 30k docs/day Monitoring
        batch_1 = BatchJobDB(
            batch_id="BATCH-20261114-001",
            name="Daily Ingestion AP Circle - Wave 1",
            status="COMPLETED",
            total_files=15000,
            processed_count=15000,
            auto_approved_count=14880,
            manual_review_count=120,
            failed_count=0,
            throughput_docs_per_sec=38.4,
            started_at=utc_now() - timedelta(hours=6),
            completed_at=utc_now() - timedelta(hours=5, minutes=53),
            config_params=json.dumps({"num_workers": 8, "threshold": 0.85}),
            error_summary="{}",
            created_at=utc_now() - timedelta(hours=6),
        )

        batch_2 = BatchJobDB(
            batch_id="BATCH-20261114-002",
            name="Daily Ingestion AP Circle - Wave 2",
            status="RUNNING",
            total_files=15000,
            processed_count=8450,
            auto_approved_count=8390,
            manual_review_count=60,
            failed_count=0,
            throughput_docs_per_sec=39.1,
            started_at=utc_now() - timedelta(minutes=30),
            completed_at=None,
            config_params=json.dumps({"num_workers": 8, "threshold": 0.85}),
            error_summary="{}",
            created_at=utc_now() - timedelta(minutes=30),
        )

        session.add(batch_1)
        session.add(batch_2)

        session.commit()
        logger.info("Database seeding successfully committed.")
    except Exception as ex:
        session.rollback()
        logger.error(f"Seeding failed: {ex}", exc_info=True)
        raise
    finally:
        session.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seed_database(force=True)
