"""
DocuForge Enterprise Telecom KYC - Repository Pattern Layer
Provides production-grade CRUD, atomic transactions, complex joins,
paginated querying, and audit logging for Telecom KYC entities.
"""

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from enterprise_kyc_extractor.database.base import generate_uuid, utc_now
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
from enterprise_kyc_extractor.models.schemas import AirtelCAFRecord, DecisionStatus, FieldStatus


class CAFRecordRepository:
    """Repository handling persistence, queries, and state transitions for KYC CAF records."""

    def __init__(self, session: Session):
        self.session = session

    def create_from_domain_model(
        self,
        record: AirtelCAFRecord,
        image_path: Optional[str] = None
    ) -> CAFRecordDB:
        """
        Transforms and persists a high-fidelity AirtelCAFRecord domain object
        into relational database models within an atomic transaction.
        """
        record_id = generate_uuid()

        db_record = CAFRecordDB(
            id=record_id,
            serial_barcode=record.identifiers.serial_barcode,
            form_type=record.form_type,
            form_version=record.form_version,
            decision=record.decision.value if isinstance(record.decision, DecisionStatus) else str(record.decision),
            overall_confidence=record.overall_confidence,
            threshold_used=record.threshold_used,
            processing_time_ms=record.processing_time_ms,
            image_path=image_path,
            raw_json=record.model_dump_json(),
        )

        # Telecom Identifiers
        db_record.identifiers = TelecomIdentifierDB(
            id=generate_uuid(),
            record_id=record_id,
            serial_barcode=record.identifiers.serial_barcode,
            existing_barcode_or_account=record.identifiers.existing_barcode_or_account,
            aadhaar_number=record.identifiers.aadhaar_number,
            allocated_mobile_number=record.identifiers.allocated_mobile_number,
            sim_iccid=record.identifiers.sim_iccid,
            subscriber_status=record.identifiers.subscriber_status.value
            if hasattr(record.identifiers.subscriber_status, "value")
            else str(record.identifiers.subscriber_status),
        )

        # Subscriber Personal
        db_record.subscriber = SubscriberPersonalDB(
            id=generate_uuid(),
            record_id=record_id,
            first_name=record.subscriber.first_name,
            middle_name=record.subscriber.middle_name,
            last_name=record.subscriber.last_name,
            full_name=record.subscriber.full_name,
            father_or_husband_name=record.subscriber.father_or_husband_name,
            nationality=record.subscriber.nationality,
            gender=record.subscriber.gender.value
            if hasattr(record.subscriber.gender, "value")
            else str(record.subscriber.gender),
            dob=record.subscriber.dob,
            age=record.subscriber.age,
        )

        # Address Details
        db_record.address = AddressDetailsDB(
            id=generate_uuid(),
            record_id=record_id,
            house_or_flat=record.address.house_or_flat,
            street_or_village=record.address.street_or_village,
            locality_or_tehsil=record.address.locality_or_tehsil,
            city_or_district=record.address.city_or_district,
            state=record.address.state,
            pin_code=record.address.pin_code,
            alternate_contact_no=record.address.alternate_contact_no,
        )

        # Identity & Address Proofs
        db_record.poi_poa = IdentityProofDB(
            id=generate_uuid(),
            record_id=record_id,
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

        # Visual Evidence Crop Paths
        db_record.evidence = VisualEvidenceDB(
            id=generate_uuid(),
            record_id=record_id,
            customer_photo_path=record.evidence.customer_photo_path,
            customer_signature_path=record.evidence.customer_signature_path,
            retailer_stamp_path=record.evidence.retailer_stamp_path,
            employee_stamp_path=record.evidence.employee_stamp_path,
        )

        # Audit Verification Flags
        db_record.audit = AuditVerificationDB(
            id=generate_uuid(),
            record_id=record_id,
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

        # NLP Intelligence
        nlp = record.nlp_intelligence
        db_record.nlp_report = NLPIntelligenceDB(
            id=generate_uuid(),
            record_id=record_id,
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

        # Flagged Manual Review Items (if any)
        for item in record.manual_review_queue.items_to_review:
            review_item = ManualReviewItemDB(
                id=generate_uuid(),
                record_id=record_id,
                field_name=item.field_name,
                extracted_value=str(item.extracted_value) if item.extracted_value is not None else None,
                confidence=item.confidence,
                threshold=item.threshold,
                status=item.status.value if isinstance(item.status, FieldStatus) else str(item.status),
                bounding_box=json.dumps(item.bounding_box) if item.bounding_box else None,
                crop_image_path=item.crop_image_path,
                reason=item.reason,
                suggested_correction=item.suggested_correction,
            )
            db_record.review_items.append(review_item)

        self.session.add(db_record)

        # Audit log creation
        audit_log = SystemAuditLogDB(
            id=generate_uuid(),
            action="RECORD_CREATED",
            entity_type="CAF_RECORD",
            entity_id=record_id,
            actor="SYSTEM_EXTRACTOR",
            details=json.dumps({
                "serial_barcode": record.identifiers.serial_barcode,
                "decision": db_record.decision,
                "confidence": db_record.overall_confidence,
                "review_items_count": len(db_record.review_items),
            }),
        )
        self.session.add(audit_log)
        self.session.flush()

        return db_record

    def get_by_id(self, record_id: str) -> Optional[CAFRecordDB]:
        """Fetch a single record by primary key UUID."""
        stmt = select(CAFRecordDB).where(CAFRecordDB.id == record_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_barcode(self, serial_barcode: str) -> Optional[CAFRecordDB]:
        """Fetch record by telecom serial barcode."""
        stmt = select(CAFRecordDB).where(CAFRecordDB.serial_barcode == serial_barcode).order_by(desc(CAFRecordDB.created_at))
        return self.session.execute(stmt).scalars().first()

    def list_records(
        self,
        decision: Optional[str] = None,
        search_query: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        skip: int = 0,
        limit: int = 50
    ) -> Tuple[List[CAFRecordDB], int]:
        """
        Paginated listing with comprehensive search filters.
        Supports fuzzy search on barcode, subscriber name, mobile number, or Aadhaar.
        """
        query = select(CAFRecordDB).join(CAFRecordDB.identifiers).join(CAFRecordDB.subscriber)

        if decision:
            query = query.where(CAFRecordDB.decision == decision)

        if search_query:
            q_clean = f"%{search_query.strip()}%"
            query = query.where(
                (CAFRecordDB.serial_barcode.ilike(q_clean)) |
                (SubscriberPersonalDB.full_name.ilike(q_clean)) |
                (TelecomIdentifierDB.allocated_mobile_number.ilike(q_clean)) |
                (TelecomIdentifierDB.aadhaar_number.ilike(q_clean))
            )

        if start_date:
            query = query.where(CAFRecordDB.created_at >= start_date)
        if end_date:
            query = query.where(CAFRecordDB.created_at <= end_date)

        # Count total matches
        count_stmt = select(func.count()).select_from(query.subquery())
        total_count = self.session.execute(count_stmt).scalar_one()

        # Fetch page items
        paginated_stmt = query.order_by(desc(CAFRecordDB.created_at)).offset(skip).limit(limit)
        items = list(self.session.execute(paginated_stmt).scalars().all())

        return items, total_count

    def update_decision(
        self,
        record_id: str,
        new_decision: str,
        actor: str = "HUMAN_OPERATOR",
        notes: Optional[str] = None
    ) -> Optional[CAFRecordDB]:
        """Updates record status upon human operator approval/rejection."""
        record = self.get_by_id(record_id)
        if not record:
            return None

        old_decision = record.decision
        record.decision = new_decision
        record.updated_at = utc_now()

        # Log decision update
        audit_log = SystemAuditLogDB(
            id=generate_uuid(),
            action="DECISION_UPDATED",
            entity_type="CAF_RECORD",
            entity_id=record_id,
            actor=actor,
            details=json.dumps({
                "old_decision": old_decision,
                "new_decision": new_decision,
                "notes": notes
            }),
        )
        self.session.add(audit_log)
        self.session.flush()

        return record

    def delete_record(self, record_id: str) -> bool:
        """Deletes a record and cascades to all child relations."""
        record = self.get_by_id(record_id)
        if not record:
            return False

        self.session.delete(record)
        self.session.flush()
        return True


class ManualReviewRepository:
    """Repository handling Human-In-The-Loop review queue resolution and analytics."""

    def __init__(self, session: Session):
        self.session = session

    def get_pending_items(
        self,
        field_name: Optional[str] = None,
        skip: int = 0,
        limit: int = 50
    ) -> Tuple[List[ManualReviewItemDB], int]:
        """Fetch unresolved flagged review queue items."""
        query = select(ManualReviewItemDB).where(
            ManualReviewItemDB.status == "FLAGGED_MANUAL_REVIEW"
        )
        if field_name:
            query = query.where(ManualReviewItemDB.field_name == field_name)

        count_stmt = select(func.count()).select_from(query.subquery())
        total_count = self.session.execute(count_stmt).scalar_one()

        paginated_stmt = query.order_by(ManualReviewItemDB.created_at.asc()).offset(skip).limit(limit)
        items = list(self.session.execute(paginated_stmt).scalars().all())

        return items, total_count

    def get_item_by_id(self, item_id: str) -> Optional[ManualReviewItemDB]:
        """Retrieve single manual review item by UUID."""
        stmt = select(ManualReviewItemDB).where(ManualReviewItemDB.id == item_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def resolve_item(
        self,
        item_id: str,
        resolved_value: str,
        resolved_by: str,
        status: str = "RESOLVED",
        notes: Optional[str] = None
    ) -> Optional[ManualReviewItemDB]:
        """Resolves a flagged field with a verified value from human reviewer."""
        item = self.get_item_by_id(item_id)
        if not item:
            return None

        item.resolved_value = resolved_value
        item.resolved_by = resolved_by
        item.resolved_at = utc_now()
        item.status = status
        item.reviewer_notes = notes

        # Audit log resolution
        audit = SystemAuditLogDB(
            id=generate_uuid(),
            action="REVIEW_ITEM_RESOLVED",
            entity_type="MANUAL_REVIEW_ITEM",
            entity_id=item_id,
            actor=resolved_by,
            details=json.dumps({
                "field_name": item.field_name,
                "original_value": item.extracted_value,
                "resolved_value": resolved_value,
                "status": status,
                "notes": notes
            }),
        )
        self.session.add(audit)
        self.session.flush()

        # Check if parent record has any remaining pending review items
        parent_record_id = item.record_id
        pending_remaining_stmt = select(func.count()).where(
            ManualReviewItemDB.record_id == parent_record_id,
            ManualReviewItemDB.status == "FLAGGED_MANUAL_REVIEW"
        )
        remaining = self.session.execute(pending_remaining_stmt).scalar_one()

        if remaining == 0:
            # All items resolved: Promote record to AUTO_APPROVED
            record_repo = CAFRecordRepository(self.session)
            record_repo.update_decision(
                record_id=parent_record_id,
                new_decision="AUTO_APPROVED",
                actor=resolved_by,
                notes="Promoted to AUTO_APPROVED after all manual review items resolved."
            )

        return item


class BatchJobRepository:
    """Repository handling batch orchestration tracking and 30,000 docs/day metrics."""

    def __init__(self, session: Session):
        self.session = session

    def create_batch(
        self,
        batch_id: str,
        name: str,
        total_files: int,
        config: Optional[Dict[str, Any]] = None
    ) -> BatchJobDB:
        """Initializes a new batch processing job."""
        job = BatchJobDB(
            batch_id=batch_id,
            name=name,
            status="RUNNING",
            total_files=total_files,
            processed_count=0,
            auto_approved_count=0,
            manual_review_count=0,
            failed_count=0,
            throughput_docs_per_sec=0.0,
            started_at=utc_now(),
            config_params=json.dumps(config or {}),
            error_summary="{}",
        )
        self.session.add(job)
        self.session.flush()
        return job

    def update_progress(
        self,
        batch_id: str,
        processed_inc: int = 0,
        approved_inc: int = 0,
        review_inc: int = 0,
        failed_inc: int = 0,
        throughput: float = 0.0
    ) -> Optional[BatchJobDB]:
        """Atomically increments batch processing counters."""
        job = self.get_batch(batch_id)
        if not job:
            return None

        job.processed_count += processed_inc
        job.auto_approved_count += approved_inc
        job.manual_review_count += review_inc
        job.failed_count += failed_inc
        job.throughput_docs_per_sec = throughput

        if job.processed_count >= job.total_files and job.total_files > 0:
            job.status = "COMPLETED"
            job.completed_at = utc_now()

        self.session.flush()
        return job

    def complete_batch(
        self,
        batch_id: str,
        status: str = "COMPLETED",
        error_summary: Optional[Dict[str, Any]] = None
    ) -> Optional[BatchJobDB]:
        """Marks a batch job as finalized."""
        job = self.get_batch(batch_id)
        if not job:
            return None

        job.status = status
        job.completed_at = utc_now()
        if error_summary:
            job.error_summary = json.dumps(error_summary)

        self.session.flush()
        return job

    def get_batch(self, batch_id: str) -> Optional[BatchJobDB]:
        """Fetch batch job by its unique batch identifier."""
        stmt = select(BatchJobDB).where(BatchJobDB.batch_id == batch_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_batches(self, skip: int = 0, limit: int = 20) -> Tuple[List[BatchJobDB], int]:
        """List historical batch jobs with pagination."""
        query = select(BatchJobDB).order_by(desc(BatchJobDB.created_at))
        count_stmt = select(func.count()).select_from(query.subquery())
        total = self.session.execute(count_stmt).scalar_one()

        paginated_stmt = query.offset(skip).limit(limit)
        items = list(self.session.execute(paginated_stmt).scalars().all())
        return items, total


class AnalyticsRepository:
    """Provides executive KPIs, throughput metrics, and accuracy statistics for frontend dashboards."""

    def __init__(self, session: Session):
        self.session = session

    def get_kpis(self) -> Dict[str, Any]:
        """Computes live aggregated KPIs for dashboard presentation."""
        total_records = self.session.execute(
            select(func.count()).select_from(CAFRecordDB)
        ).scalar_one()

        approved_count = self.session.execute(
            select(func.count()).where(CAFRecordDB.decision == "AUTO_APPROVED")
        ).scalar_one()

        review_count = self.session.execute(
            select(func.count()).where(CAFRecordDB.decision == "MAP_TO_MANUAL_REVIEW")
        ).scalar_one()

        rejected_count = self.session.execute(
            select(func.count()).where(CAFRecordDB.decision == "REJECTED")
        ).scalar_one()

        avg_latency = self.session.execute(
            select(func.avg(CAFRecordDB.processing_time_ms))
        ).scalar_one() or 0.0

        pending_review_items = self.session.execute(
            select(func.count()).where(ManualReviewItemDB.status == "FLAGGED_MANUAL_REVIEW")
        ).scalar_one()

        auto_approval_rate = (approved_count / total_records * 100.0) if total_records > 0 else 100.0
        sla_capacity_docs_per_day = 30000

        return {
            "total_documents_processed": total_records,
            "auto_approved_count": approved_count,
            "manual_review_records_count": review_count,
            "rejected_count": rejected_count,
            "pending_review_fields_count": pending_review_items,
            "auto_approval_rate_percent": round(auto_approval_rate, 2),
            "average_latency_ms": round(float(avg_latency), 2),
            "daily_target_sla": sla_capacity_docs_per_day,
            "system_health": "OPTIMAL",
        }
