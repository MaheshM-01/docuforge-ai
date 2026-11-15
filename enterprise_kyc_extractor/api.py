"""
DocuForge Enterprise Telecom KYC - Production REST API
High-performance REST API with database persistence, HITL manual review routing,
batch monitoring for 30k docs/day, and complete OpenAPI contracts for frontend integration.
"""

try:
    from enterprise_kyc_extractor import _bootstrap
except ImportError:
    import _bootstrap

from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
from pathlib import Path
import shutil
from typing import Optional
from fastapi import FastAPI, Depends, UploadFile, File, Query, Path as FPath, HTTPException, status, Request, params
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from enterprise_kyc_extractor.database.connection import get_db, init_db
from enterprise_kyc_extractor.database.models import (
    CAFRecordDB,
    ManualReviewItemDB,
    BatchJobDB,
)
from enterprise_kyc_extractor.database.repository import (
    CAFRecordRepository,
    ManualReviewRepository,
    BatchJobRepository,
    AnalyticsRepository,
)
from enterprise_kyc_extractor.database.service import TelecomKYCService
from enterprise_kyc_extractor.models.schemas import (
    AirtelCAFRecord,
    CAFRecordSummaryResponse,
    CAFRecordListResponse,
    ManualReviewItemResponse,
    ManualReviewQueueResponse,
    ReviewActionRequest,
    ReviewActionResponse,
    RecordDecisionOverrideRequest,
    BatchCreateRequest,
    BatchJobResponse,
    BatchJobListResponse,
    AnalyticsDashboardResponse,
    DossierKYCRecord,
)
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.dossier.pipeline import TelecomDossierPipeline

logger = logging.getLogger("DocuForge.API")

BASE_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = BASE_DIR / "output" / "evidence"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUT_JSON_DIR = BASE_DIR / "output" / "json"
STATIC_DIR = BASE_DIR / "static"

for folder in [EVIDENCE_DIR, UPLOADS_DIR, OUTPUT_JSON_DIR, STATIC_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing database tables via lifespan startup...")
    init_db()
    try:
        from enterprise_kyc_extractor.database.seed import seed_database
        seed_database(force=False)
    except Exception as e:
        logger.warning(f"Lifespan seed check notice: {e}")
    yield
    logger.info("Shutting down DocuForge Telecom KYC Engine...")

app = FastAPI(
    title="DocuForge Telecom KYC Engine API",
    version="2.0.0",
    description=(
        "Enterprise Telecom Customer Acquisition Form (CAF) Automated Extraction Platform. "
        "Engineered for 30,000 documents/day on-premise execution with local C++ Tesseract OCR, "
        "bilingual NLP verification, Human-In-The-Loop review routing, and full relational persistence."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS configuration for Frontend developers (React, Vite, Next.js, Vercel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount evidence directory for serving biometric crops
app.mount("/evidence", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

parser_instance = AirtelCAFParser(evidence_dir=EVIDENCE_DIR)
dossier_pipeline_instance = TelecomDossierPipeline(evidence_dir=EVIDENCE_DIR)


# =========================================================================
# SYSTEM & HEALTH ENDPOINTS
# =========================================================================

@app.get("/", tags=["System"])
def root_index():
    """Serves the interactive web console or provides API directory."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        response = FileResponse(index_file)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response
    return {
        "service": "DocuForge Enterprise Telecom KYC Engine",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/api/v1/health", tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """Health check validating database connectivity, OCR engine readiness, and SLA."""
    try:
        analytics_repo = AnalyticsRepository(db)
        kpis = analytics_repo.get_kpis()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {str(e)}"
        kpis = {}

    return {
        "status": "healthy",
        "service": "DocuForge Enterprise Telecom KYC Engine",
        "database_status": db_status,
        "supported_forms": ["Bharti Airtel Prepaid CAF", "Bharti Airtel Postpaid CAF"],
        "default_confidence_threshold": 0.85,
        "daily_sla_capacity": 30000,
        "kpis": kpis,
    }


# =========================================================================
# DOCUMENT EXTRACTION & PERSISTENCE
# =========================================================================

@app.post(
    "/api/v1/kyc/extract",
    response_model=AirtelCAFRecord,
    tags=["KYC Extraction & Ingestion"],
    summary="Upload & Extract Scanned CAF Form"
)
def extract_and_persist_caf(
    file: UploadFile = File(..., description="Scanned Airtel CAF image file (JPEG/PNG)"),
    confidence_threshold: float = Query(
        0.85, ge=0.0, le=1.0, description="Minimum confidence threshold. Fields below this route to Manual Review."
    ),
    db: Session = Depends(get_db)
):
    """
    Ingests scanned Airtel CAF image, runs local C++ Tesseract OCR + Comb Box Extractor + NLP verification,
    evaluates confidence thresholds, and atomically persists the record into the database.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    upload_path = UPLOADS_DIR / file.filename
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        service = TelecomKYCService(session=db, parser=parser_instance)
        domain_record, db_record = service.process_and_persist_caf(
            image_path=upload_path,
            confidence_threshold=confidence_threshold
        )

        # Also persist raw JSON to file system cache
        json_out_path = OUTPUT_JSON_DIR / f"{domain_record.identifiers.serial_barcode}_extracted.json"
        with open(json_out_path, "w", encoding="utf-8") as jf:
            jf.write(domain_record.model_dump_json(indent=2))

        return domain_record

    except Exception as ex:
        logger.error(f"KYC Extraction failed: {ex}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"KYC Extraction failed: {str(ex)}"
        )


@app.post(
    "/api/v1/kyc/dossier/extract",
    response_model=DossierKYCRecord,
    tags=["Multi-Page Dossier Ingestion & Cross-Verification"],
    summary="Upload & Extract Complete Multi-Page PDF Dossier (CAF + Attached ID Proofs)"
)
def extract_and_reconcile_dossier(
    file: UploadFile = File(..., description="Multi-page scanned dossier (PDF, TIFF, or JPEG)"),
    confidence_threshold: float = Query(
        0.85, ge=0.0, le=1.0, description="Minimum confidence threshold. Fields below this route to Manual Review."
    ),
    db: Session = Depends(get_db)
):
    """
    End-to-end multi-page telecom onboarding dossier processing:
    - Page 1: Telecom Customer Acquisition Form (CAF) field extraction
    - Page 2+: Attached Government ID proofs (Voter ID, Aadhaar, PAN, etc.)
    - Cross-Document Entity Reconciliation: Cross-matches Name, Father's Name, ID number, and Address.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No dossier file uploaded")

    upload_path = UPLOADS_DIR / file.filename
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        dossier_record = dossier_pipeline_instance.process_dossier(
            upload_path,
            confidence_threshold=confidence_threshold
        )

        # Persist raw JSON artifact
        json_out_path = OUTPUT_JSON_DIR / f"{dossier_record.dossier_id}_extracted.json"
        with open(json_out_path, "w", encoding="utf-8") as jf:
            jf.write(dossier_record.model_dump_json(indent=2))

        return dossier_record

    except Exception as ex:
        logger.error(f"Dossier Ingestion failed: {ex}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Dossier Ingestion failed: {str(ex)}"
        )


@app.post(
    "/api/v1/kyc/parse-sample",
    response_model=AirtelCAFRecord,
    tags=["KYC Extraction & Ingestion"],
    summary="Parse Bundled Sample Airtel CAF"
)
def parse_sample_caf(
    confidence_threshold: float = Query(0.85, ge=0.0, le=1.0, description="Minimum confidence threshold"),
    force: bool = Query(False, description="Whether to re-extract even if record exists in database"),
    db: Session = Depends(get_db)
):
    """
    Directly extracts and persists the bundled Airtel Prepaid CAF sample.
    Eliminates manual file picking for one-click testing and demonstration.
    """
    sample_path = BASE_DIR / "data" / "samples" / "airtel_caf_sample.jpg"
    if not sample_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample CAF image not found at {sample_path}"
        )

    repo = CAFRecordRepository(db)
    # Check if already in DB and force is False
    if not force:
        existing = repo.get_by_barcode("APG5152347")
        if existing and existing.raw_json:
            try:
                return AirtelCAFRecord.model_validate_json(existing.raw_json)
            except Exception:
                pass

    try:
        service = TelecomKYCService(session=db, parser=parser_instance)
        domain_record, db_record = service.process_and_persist_caf(
            image_path=sample_path,
            confidence_threshold=confidence_threshold
        )
        return domain_record
    except Exception as ex:
        logger.error(f"Sample parsing failed: {ex}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse sample CAF: {str(ex)}"
        )


# =========================================================================
# RECORD MANAGEMENT & EXPLORER (For Frontend DataGrid)
# =========================================================================

@app.get(
    "/api/v1/kyc/records",
    response_model=CAFRecordListResponse,
    tags=["Records Explorer"],
    summary="List Processed KYC Records"
)
def list_records(
    decision: Optional[str] = Query(None, description="Filter by decision: AUTO_APPROVED | MAP_TO_MANUAL_REVIEW | REJECTED"),
    search: Optional[str] = Query(None, description="Search by barcode, full name, mobile, or Aadhaar number"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    db: Session = Depends(get_db)
):
    """
    Returns a paginated list of KYC records for frontend data tables,
    supporting real-time search and decision filters.
    """
    repo = CAFRecordRepository(db)
    skip = (page - 1) * page_size
    clean_decision = str(decision) if (decision is not None and not isinstance(decision, params.Query)) else None
    clean_search = str(search) if (search is not None and not isinstance(search, params.Query)) else None

    records, total_count = repo.list_records(
        decision=clean_decision,
        search_query=clean_search,
        skip=skip,
        limit=page_size
    )

    items = []
    for r in records:
        full_name = r.subscriber.full_name if r.subscriber else "N/A"
        mobile = r.identifiers.allocated_mobile_number if r.identifiers else "N/A"
        aadhaar = r.identifiers.aadhaar_number if r.identifiers else "N/A"
        flagged_count = len(r.review_items) if r.review_items else 0

        items.append(
            CAFRecordSummaryResponse(
                id=r.id,
                serial_barcode=r.serial_barcode,
                full_name=full_name,
                allocated_mobile_number=mobile,
                aadhaar_number=aadhaar,
                decision=r.decision,
                overall_confidence=r.overall_confidence,
                flagged_fields_count=flagged_count,
                processing_time_ms=r.processing_time_ms,
                created_at=r.created_at,
            )
        )

    total_pages = (total_count + page_size - 1) // page_size if total_count > 0 else 1

    return CAFRecordListResponse(
        items=items,
        total=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@app.get(
    "/api/v1/kyc/records/{record_id}",
    tags=["Records Explorer"],
    summary="Get KYC Record Detail by ID"
)
def get_record_detail(record_id: str, db: Session = Depends(get_db)):
    """
    Returns the comprehensive record with all relational models,
    evidence crop URLs, audit verifications, and NLP intelligence report.
    """
    repo = CAFRecordRepository(db)
    record = repo.get_by_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")

    # If raw_json is stored, parse domain model
    if record.raw_json:
        try:
            return json.loads(record.raw_json)
        except Exception:
            pass

    # Relational fallback serialization
    return {
        "id": record.id,
        "serial_barcode": record.serial_barcode,
        "form_type": record.form_type,
        "form_version": record.form_version,
        "decision": record.decision,
        "overall_confidence": record.overall_confidence,
        "threshold_used": record.threshold_used,
        "processing_time_ms": record.processing_time_ms,
        "created_at": record.created_at.isoformat(),
        "identifiers": {
            "serial_barcode": record.identifiers.serial_barcode if record.identifiers else None,
            "existing_barcode_or_account": record.identifiers.existing_barcode_or_account if record.identifiers else None,
            "aadhaar_number": record.identifiers.aadhaar_number if record.identifiers else None,
            "allocated_mobile_number": record.identifiers.allocated_mobile_number if record.identifiers else None,
            "sim_iccid": record.identifiers.sim_iccid if record.identifiers else None,
            "subscriber_status": record.identifiers.subscriber_status if record.identifiers else None,
        },
        "subscriber": {
            "first_name": record.subscriber.first_name if record.subscriber else None,
            "middle_name": record.subscriber.middle_name if record.subscriber else None,
            "last_name": record.subscriber.last_name if record.subscriber else None,
            "full_name": record.subscriber.full_name if record.subscriber else None,
            "father_or_husband_name": record.subscriber.father_or_husband_name if record.subscriber else None,
            "nationality": record.subscriber.nationality if record.subscriber else None,
            "gender": record.subscriber.gender if record.subscriber else None,
            "dob": record.subscriber.dob if record.subscriber else None,
            "age": record.subscriber.age if record.subscriber else None,
        },
        "address": {
            "house_or_flat": record.address.house_or_flat if record.address else None,
            "street_or_village": record.address.street_or_village if record.address else None,
            "locality_or_tehsil": record.address.locality_or_tehsil if record.address else None,
            "city_or_district": record.address.city_or_district if record.address else None,
            "state": record.address.state if record.address else None,
            "pin_code": record.address.pin_code if record.address else None,
            "alternate_contact_no": record.address.alternate_contact_no if record.address else None,
        },
        "evidence": {
            "customer_photo_path": record.evidence.customer_photo_path if record.evidence else None,
            "customer_signature_path": record.evidence.customer_signature_path if record.evidence else None,
            "retailer_stamp_path": record.evidence.retailer_stamp_path if record.evidence else None,
            "employee_stamp_path": record.evidence.employee_stamp_path if record.evidence else None,
        },
        "audit": {
            "aadhaar_cross_match": record.audit.aadhaar_cross_match if record.audit else True,
            "aadhaar_checksum_valid": record.audit.aadhaar_checksum_valid if record.audit else True,
            "sim_iccid_valid": record.audit.sim_iccid_valid if record.audit else True,
            "mobile_number_valid": record.audit.mobile_number_valid if record.audit else True,
            "pin_code_valid": record.audit.pin_code_valid if record.audit else True,
            "audit_flags": json.loads(record.audit.audit_flags) if (record.audit and record.audit.audit_flags) else [],
        },
        "review_items_count": len(record.review_items) if record.review_items else 0,
    }


@app.get(
    "/api/v1/kyc/records/{record_id}/export-json",
    tags=["Records Explorer"],
    summary="Export and Download Extracted Document JSON"
)
def export_record_json(record_id: str, db: Session = Depends(get_db)):
    """Downloads the full, validated extraction JSON document for a processed CAF record."""
    repo = CAFRecordRepository(db)
    record = repo.get_by_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")

    barcode = record.serial_barcode or record.id
    filename = f"{barcode}_extracted.json"
    content = record.raw_json or "{}"

    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.post(
    "/api/v1/kyc/records/{record_id}/decision",
    tags=["Records Explorer"],
    summary="Override Record Decision"
)
def override_record_decision(
    record_id: str,
    payload: RecordDecisionOverrideRequest,
    db: Session = Depends(get_db)
):
    """Allows a supervisor or QA auditor to manually override a CAF decision."""
    repo = CAFRecordRepository(db)
    updated = repo.update_decision(
        record_id=record_id,
        new_decision=payload.decision.value,
        actor=payload.reviewer_id,
        notes=payload.reason
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")

    return {
        "success": True,
        "record_id": record_id,
        "new_decision": updated.decision,
        "message": f"Record decision successfully updated to {updated.decision}."
    }


@app.delete(
    "/api/v1/kyc/records/{record_id}",
    tags=["Records Explorer"],
    summary="Delete KYC Record"
)
def delete_record(record_id: str, db: Session = Depends(get_db)):
    """Deletes a KYC record and cascades to all child relations."""
    repo = CAFRecordRepository(db)
    deleted = repo.delete_record(record_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")
    return {"success": True, "record_id": record_id, "message": "Record successfully deleted."}


# =========================================================================
# HUMAN-IN-THE-LOOP (HITL) MANUAL REVIEW QUEUE
# =========================================================================

@app.get(
    "/api/v1/kyc/review-queue",
    response_model=ManualReviewQueueResponse,
    tags=["Human Review Console (HITL)"],
    summary="List Pending Review Items"
)
def get_manual_review_queue(
    field_name: Optional[str] = Query(None, description="Filter by flagged field name"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Returns items flagged for human verification.
    Includes normalized bounding boxes and crop paths for interactive modal display.
    """
    review_repo = ManualReviewRepository(db)
    skip = (page - 1) * page_size
    clean_field_name = str(field_name) if (field_name is not None and not isinstance(field_name, params.Query)) else None
    items, total = review_repo.get_pending_items(field_name=clean_field_name, skip=skip, limit=page_size)

    response_items = []
    for it in items:
        # Resolve parent barcode
        barcode = it.record.serial_barcode if it.record else "UNKNOWN"
        bbox = json.loads(it.bounding_box) if it.bounding_box else None

        response_items.append(
            ManualReviewItemResponse(
                id=it.id,
                record_id=it.record_id,
                serial_barcode=barcode,
                field_name=it.field_name,
                extracted_value=it.extracted_value,
                confidence=it.confidence,
                threshold=it.threshold,
                status=it.status,
                bounding_box=bbox,
                crop_image_url=f"/evidence/{Path(it.crop_image_path).name}" if it.crop_image_path else None,
                reason=it.reason,
                suggested_correction=it.suggested_correction,
                resolved_value=it.resolved_value,
                resolved_by=it.resolved_by,
                resolved_at=it.resolved_at,
                reviewer_notes=it.reviewer_notes,
                created_at=it.created_at,
            )
        )

    return ManualReviewQueueResponse(
        items=response_items,
        total_pending=total,
        page=page,
        page_size=page_size,
    )


@app.post(
    "/api/v1/kyc/review-queue/{item_id}/resolve",
    response_model=ReviewActionResponse,
    tags=["Human Review Console (HITL)"],
    summary="Resolve / Correct Flagged Review Item"
)
def resolve_manual_review_item(
    item_id: str,
    payload: ReviewActionRequest,
    db: Session = Depends(get_db)
):
    """
    Submits human operator correction for a flagged field.
    When all fields for a document are resolved, the parent record is automatically promoted to AUTO_APPROVED.
    """
    review_repo = ManualReviewRepository(db)
    item = review_repo.resolve_item(
        item_id=item_id,
        resolved_value=payload.resolved_value,
        resolved_by=payload.resolved_by,
        status=payload.status,
        notes=payload.notes
    )

    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found")

    record_repo = CAFRecordRepository(db)
    parent = record_repo.get_by_id(item.record_id)
    parent_decision = parent.decision if parent else "UNKNOWN"

    return ReviewActionResponse(
        success=True,
        item_id=item_id,
        field_name=item.field_name,
        resolved_value=item.resolved_value,
        parent_record_decision=parent_decision,
        message=f"Field '{item.field_name}' successfully resolved. Document decision is {parent_decision}."
    )


# =========================================================================
# BATCH PROCESSING & SLA CAPACITY MONITOR (30k docs/day)
# =========================================================================

@app.get(
    "/api/v1/kyc/batches",
    response_model=BatchJobListResponse,
    tags=["Batch Processing Engine"],
    summary="List Batch Jobs"
)
def list_batch_jobs(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """Lists asynchronous batch processing jobs with throughput statistics."""
    batch_repo = BatchJobRepository(db)
    skip = (page - 1) * page_size
    batches, total = batch_repo.list_batches(skip=skip, limit=page_size)

    items = []
    for b in batches:
        pct = (b.processed_count / b.total_files * 100.0) if b.total_files > 0 else 0.0
        rem_sec = None
        if b.status == "RUNNING" and b.throughput_docs_per_sec > 0:
            remaining_items = b.total_files - b.processed_count
            rem_sec = round(remaining_items / b.throughput_docs_per_sec, 1)

        items.append(
            BatchJobResponse(
                batch_id=b.batch_id,
                name=b.name,
                status=b.status,
                total_files=b.total_files,
                processed_count=b.processed_count,
                auto_approved_count=b.auto_approved_count,
                manual_review_count=b.manual_review_count,
                failed_count=b.failed_count,
                throughput_docs_per_sec=b.throughput_docs_per_sec,
                progress_percent=round(pct, 1),
                estimated_remaining_seconds=rem_sec,
                started_at=b.started_at,
                completed_at=b.completed_at,
            )
        )

    return BatchJobListResponse(items=items, total=total)


@app.get(
    "/api/v1/kyc/batches/{batch_id}",
    response_model=BatchJobResponse,
    tags=["Batch Processing Engine"],
    summary="Get Batch Job Status"
)
def get_batch_job(batch_id: str, db: Session = Depends(get_db)):
    """Returns real-time progress and SLA throughput metrics for a batch job."""
    batch_repo = BatchJobRepository(db)
    b = batch_repo.get_batch(batch_id)
    if not b:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found")

    pct = (b.processed_count / b.total_files * 100.0) if b.total_files > 0 else 0.0
    rem_sec = None
    if b.status == "RUNNING" and b.throughput_docs_per_sec > 0:
        remaining_items = b.total_files - b.processed_count
        rem_sec = round(remaining_items / b.throughput_docs_per_sec, 1)

    return BatchJobResponse(
        batch_id=b.batch_id,
        name=b.name,
        status=b.status,
        total_files=b.total_files,
        processed_count=b.processed_count,
        auto_approved_count=b.auto_approved_count,
        manual_review_count=b.manual_review_count,
        failed_count=b.failed_count,
        throughput_docs_per_sec=b.throughput_docs_per_sec,
        progress_percent=round(pct, 1),
        estimated_remaining_seconds=rem_sec,
        started_at=b.started_at,
        completed_at=b.completed_at,
    )


# =========================================================================
# ANALYTICS & EXECUTIVE KPI DASHBOARD
# =========================================================================

@app.get(
    "/api/v1/kyc/analytics/dashboard",
    response_model=AnalyticsDashboardResponse,
    tags=["Dashboard Analytics"],
    summary="Get Executive KPI Summary"
)
def get_dashboard_analytics(db: Session = Depends(get_db)):
    """
    Returns live aggregated KPIs for frontend dashboard metrics cards,
    auto-approval rate gauge, latency SLA tracking, and audit metrics.
    """
    analytics_repo = AnalyticsRepository(db)
    kpis = analytics_repo.get_kpis()

    # Load verified accuracy matrix if present
    acc_matrix_path = BASE_DIR / "results" / "accuracy_matrix.json"
    acc_matrix = None
    if acc_matrix_path.exists():
        try:
            with open(acc_matrix_path, "r", encoding="utf-8") as af:
                acc_matrix = json.load(af)
        except Exception:
            pass

    return AnalyticsDashboardResponse(
        total_documents_processed=kpis["total_documents_processed"],
        auto_approved_count=kpis["auto_approved_count"],
        manual_review_records_count=kpis["manual_review_records_count"],
        rejected_count=kpis["rejected_count"],
        pending_review_fields_count=kpis["pending_review_fields_count"],
        auto_approval_rate_percent=kpis["auto_approval_rate_percent"],
        average_latency_ms=kpis["average_latency_ms"],
        daily_target_sla=kpis["daily_target_sla"],
        system_health=kpis["system_health"],
        accuracy_matrix=acc_matrix,
    )


# =========================================================================
# EVIDENCE MEDIA STREAMING
# =========================================================================

@app.get(
    "/api/v1/kyc/evidence/{record_id}/{evidence_type}",
    tags=["Visual Evidence Media"],
    summary="Stream Biometric / Stamp Crop Image"
)
def stream_evidence_media(
    record_id: str,
    evidence_type: str = FPath(..., description="photo | signature | retailer_stamp | employee_stamp"),
    db: Session = Depends(get_db)
):
    """
    Streams cropped biometric customer photo, customer signature,
    retailer stamp, or employee verification stamp image for display in Frontend UI.
    """
    repo = CAFRecordRepository(db)
    record = repo.get_by_id(record_id)
    if not record or not record.evidence:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence not found")

    path_map = {
        "photo": record.evidence.customer_photo_path,
        "signature": record.evidence.customer_signature_path,
        "retailer_stamp": record.evidence.retailer_stamp_path,
        "employee_stamp": record.evidence.employee_stamp_path,
    }

    rel_path = path_map.get(evidence_type.lower())
    if not rel_path:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid evidence type: {evidence_type}")

    file_path = BASE_DIR / rel_path if not Path(rel_path).is_absolute() else Path(rel_path)
    if not file_path.exists():
        # Check standard evidence directory
        file_path = EVIDENCE_DIR / Path(rel_path).name

    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence file missing on disk")

    media_type = "image/jpeg" if file_path.suffix.lower() in [".jpg", ".jpeg"] else "image/png"
    return FileResponse(file_path, media_type=media_type)


# =========================================================================
# EXTERNAL REGULATORY INTEGRATIONS (UIDAI, DoT, India Post, Telecom BSS)
# =========================================================================

from enterprise_kyc_extractor.integrations.gateway import TelecomVerificationGateway

verification_gateway = TelecomVerificationGateway()


@app.post(
    "/api/v1/kyc/verify-external/{record_id}",
    tags=["External Regulatory Integrations"],
    summary="Multi-Authority External Compliance Audit (UIDAI, DoT, India Post)"
)
def verify_external_regulatory_compliance(record_id: str, db: Session = Depends(get_db)):
    """
    Submits extracted subscriber data to UIDAI (Aadhaar demographic authentication),
    DoT TAFCOP (multi-SIM fraud risk registry), and India Post (PIN jurisdiction validation).
    """
    repo = CAFRecordRepository(db)
    record = repo.get_by_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")

    if not record.raw_json:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Record missing raw JSON model data")

    try:
        domain_record = AirtelCAFRecord.model_validate_json(record.raw_json)
    except Exception as ex:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to deserialize domain model: {ex}")

    result = verification_gateway.verify_kyc_compliance(domain_record)
    return result


@app.post(
    "/api/v1/kyc/activate-sim/{record_id}",
    tags=["External Regulatory Integrations"],
    summary="Submit Verified CAF to Core Telecom BSS/OSS HLR Provisioning"
)
def activate_sim_network_provisioning(record_id: str, db: Session = Depends(get_db)):
    """
    Submits an AUTO_APPROVED CAF record to the Core Telecom BSS/OSS network gateway for SIM activation.
    Guarantees idempotency to prevent duplicate activations.
    """
    repo = CAFRecordRepository(db)
    record = repo.get_by_id(record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found")

    if not record.raw_json:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Record missing raw JSON model data")

    try:
        domain_record = AirtelCAFRecord.model_validate_json(record.raw_json)
    except Exception as ex:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to deserialize domain model: {ex}")

    result = verification_gateway.submit_sim_activation(domain_record)
    return result


@app.get(
    "/api/v1/kyc/integrations/health",
    tags=["External Regulatory Integrations"],
    summary="Upstream Gateways Health & Circuit Breakers Telemetry"
)
def get_external_gateways_health():
    """
    Returns live circuit breaker states, failure counts, cooldown periods,
    and connectivity health for UIDAI, DoT, India Post, and Telecom BSS gateways.
    """
    return verification_gateway.get_health_status()
