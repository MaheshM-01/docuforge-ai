"""
DocuForge AI — Human Review & Correction Workflow Test Suite
Phase 8: Unit and integration tests covering:
  - Review queue creation, priority assignment, and tenant-based filtering
  - Reviewer task locking and assignment
  - Field-level correction application (override, flag unreadable)
  - Reviewer annotations and evidence comments
  - Automated revalidation lifecycle (recovering from FAIL/MANUAL_REVIEW to APPROVED)
  - Complete immutable audit trail tracking
  - Task approval and rejection
"""

from decimal import Decimal
import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ValidationFinding,
    DocumentValidationReport,
)
from validation.service import DocumentValidationService
from workflows.models import (
    ReviewTaskStatus,
    ReviewPriority,
    CorrectionAction,
    FieldCorrection,
    ReviewerAnnotation,
    ReviewTask,
)
from workflows.review_service import ReviewQueueManager


def _make_dummy_report(verdict: ComplianceVerdict, has_crit: bool = False) -> DocumentValidationReport:
    findings = []
    if has_crit:
        findings.append(ValidationFinding(
            finding_id="fnd_crit",
            rule_id="RULE_TEST",
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_CRITICAL_TEST",
            human_readable_message="Critical test failure",
            document_id="doc_rev_01"
        ))
    return DocumentValidationReport(
        document_id="doc_rev_01",
        execution_id="exec_rev_01",
        verdict=verdict,
        findings=findings
    )


class TestReviewQueueManagement:
    """Tests review task creation, priority calculation, and queue filtering."""

    def test_create_review_task_auto_priority_high_on_critical_finding(self):
        qm = ReviewQueueManager()
        rep = _make_dummy_report(ComplianceVerdict.FAIL, has_crit=True)
        task = qm.create_review_task(rep, document_class="invoice", tenant_id="tenant_01")

        assert task.status == ReviewTaskStatus.PENDING
        assert task.priority == ReviewPriority.HIGH
        assert task.tenant_id == "tenant_01"
        assert len(task.audit_trail) == 1
        assert task.audit_trail[0].action == "enqueued"

    def test_queue_filtering_by_tenant_and_status(self):
        qm = ReviewQueueManager()
        t1 = qm.create_review_task(_make_dummy_report(ComplianceVerdict.FAIL), "invoice", tenant_id="tenant_A")
        t2 = qm.create_review_task(_make_dummy_report(ComplianceVerdict.MANUAL_REVIEW), "pan_card", tenant_id="tenant_B")

        queue_a = qm.get_queue(tenant_id="tenant_A")
        assert len(queue_a) == 1
        assert queue_a[0].task_id == t1.task_id

        queue_b = qm.get_queue(tenant_id="tenant_B")
        assert len(queue_b) == 1
        assert queue_b[0].task_id == t2.task_id

    def test_assign_reviewer_locks_task_in_review(self):
        qm = ReviewQueueManager()
        task = qm.create_review_task(_make_dummy_report(ComplianceVerdict.MANUAL_REVIEW), "invoice")
        updated = qm.assign_task(task.task_id, reviewer_id="analyst_alice")

        assert updated.status == ReviewTaskStatus.IN_REVIEW
        assert updated.assigned_reviewer_id == "analyst_alice"
        assert updated.audit_trail[-1].action == "assigned"


class TestCorrectionAndRevalidationWorkflow:
    """Tests applying corrections and automated revalidation pipeline."""

    def test_correction_and_successful_revalidation(self):
        val_service = DocumentValidationService()
        qm = ReviewQueueManager(validation_service=val_service)

        # 1. Base document has arithmetic error: subtotal 1000 + tax 180 != total 1500
        base_fields = {
            "invoice_number": "INV-CORR-01",
            "invoice_date": "2026-01-15",
            "due_date": "2026-02-15",
            "subtotal_amount": "1000.00",
            "tax_amount": "180.00",
            "total_amount": "1500.00",  # Corrupted OCR total!
            "currency": "INR"
        }
        initial_report = val_service.validate_document(
            document_id="doc_corr_01",
            document_class="invoice",
            extracted_fields=base_fields
        )
        assert initial_report.verdict == ComplianceVerdict.FAIL

        # 2. Enqueue for review
        task = qm.create_review_task(initial_report, document_class="invoice")
        qm.assign_task(task.task_id, reviewer_id="analyst_bob")

        # 3. Reviewer applies correction: overrides total_amount with correct 1180.00
        correction = FieldCorrection(
            correction_id="corr_01",
            field_name="total_amount",
            original_value="1500.00",
            corrected_value="1180.00",
            action=CorrectionAction.OVERRIDE_VALUE,
            reason="Corrected OCR misread of digit 1 vs 5 from physical scan",
            reviewer_id="analyst_bob"
        )
        qm.apply_field_correction(task.task_id, correction)

        # 4. Reviewer adds annotation
        annotation = ReviewerAnnotation(
            annotation_id="anno_01",
            reviewer_id="analyst_bob",
            comment="Verified line items and tax stamp on physical invoice",
            page_number=1
        )
        qm.add_annotation(task.task_id, annotation)

        # 5. Revalidate
        reval_report = qm.revalidate_task(task.task_id, base_extracted_fields=base_fields)

        # 6. Verify task transitioned to APPROVED and report verdict is PASS
        assert reval_report.verdict == ComplianceVerdict.PASS
        task_refreshed = qm._get_task(task.task_id)
        assert task_refreshed.status == ReviewTaskStatus.APPROVED
        assert task_refreshed.resolved_at is not None
        assert len(task_refreshed.corrections) == 1
        assert len(task_refreshed.annotations) == 1

        # Check full audit provenance
        actions = [entry.action for entry in task_refreshed.audit_trail]
        assert "enqueued" in actions
        assert "assigned" in actions
        assert "correction_applied" in actions
        assert "annotated" in actions
        assert "revalidated" in actions

    def test_approve_and_reject_actions(self):
        qm = ReviewQueueManager()
        t1 = qm.create_review_task(_make_dummy_report(ComplianceVerdict.MANUAL_REVIEW), "pan_card")
        approved = qm.approve_task(t1.task_id, reviewer_id="supervisor_carol", notes="Verified identity manually")
        assert approved.status == ReviewTaskStatus.APPROVED
        assert approved.audit_trail[-1].action == "approved"

        t2 = qm.create_review_task(_make_dummy_report(ComplianceVerdict.FAIL), "invoice")
        rejected = qm.reject_task(t2.task_id, reviewer_id="supervisor_carol", reason="Fraudulent document submission")
        assert rejected.status == ReviewTaskStatus.REJECTED
        assert rejected.audit_trail[-1].action == "rejected"
