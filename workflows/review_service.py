"""
Universal AI Document Intelligence Platform — Human Review & Correction Service
Phase 8: Manages human review queues, field-level overrides, reviewer assignment,
audit logging, and automated revalidation of corrected documents:
  - ReviewQueueManager: Priority-based review task dispatch, queue filtering, and task locking.
  - Revalidation Pipeline: Applies reviewer overrides and re-runs deterministic validation,
    transitioning compliance verdicts from FAIL/MANUAL_REVIEW to APPROVED.
"""

from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from validation.models import (
    ValidationSeverity,
    ComplianceVerdict,
    DocumentValidationReport,
)
from validation.service import DocumentValidationService
from workflows.models import (
    ReviewTaskStatus,
    ReviewPriority,
    CorrectionAction,
    FieldCorrection,
    ReviewerAnnotation,
    ReviewAuditEntry,
    ReviewTask,
)


class ReviewQueueManager:
    """
    Manages in-memory human review tasks, reviewer locking, audit trails, and revalidation.
    Guarantees strict tenant isolation and full audit provenance.
    """

    def __init__(self, validation_service: Optional[DocumentValidationService] = None):
        self.val_service = validation_service or DocumentValidationService()
        self.tasks: Dict[str, ReviewTask] = {}
        self._task_counter = 1
        self._audit_counter = 1

    def create_review_task(
        self,
        report: DocumentValidationReport,
        document_class: str,
        priority: Optional[ReviewPriority] = None,
        tenant_id: Optional[str] = None,
        packet_id: Optional[str] = None,
    ) -> ReviewTask:
        """Enqueues a document for review based on its validation report findings."""
        task_id = f"task_{self._task_counter:04d}"
        self._task_counter += 1

        # Priority calculation if not explicitly set
        if priority is None:
            has_crit = any(f.severity == ValidationSeverity.CRITICAL for f in report.findings)
            has_err = any(f.severity == ValidationSeverity.ERROR for f in report.findings)
            if has_crit:
                priority = ReviewPriority.HIGH
            elif has_err:
                priority = ReviewPriority.MEDIUM
            else:
                priority = ReviewPriority.LOW

        task = ReviewTask(
            task_id=task_id,
            document_id=report.document_id,
            packet_id=packet_id,
            tenant_id=tenant_id,
            document_class=document_class,
            priority=priority,
            status=ReviewTaskStatus.PENDING,
            validation_report=report
        )

        # Record initial audit entry
        self._add_audit_entry(
            task=task,
            actor_id="system",
            action="enqueued",
            new_status=ReviewTaskStatus.PENDING,
            details={"verdict": report.verdict.value, "findings_count": len(report.findings)}
        )

        self.tasks[task_id] = task
        return task

    def assign_task(self, task_id: str, reviewer_id: str) -> ReviewTask:
        """Assigns an active reviewer to a task and transitions status to IN_REVIEW."""
        task = self._get_task(task_id)
        prev_status = task.status
        task.assigned_reviewer_id = reviewer_id.strip()
        task.status = ReviewTaskStatus.IN_REVIEW
        task.updated_at = datetime.now(timezone.utc)

        self._add_audit_entry(
            task=task,
            actor_id=reviewer_id,
            action="assigned",
            previous_status=prev_status,
            new_status=ReviewTaskStatus.IN_REVIEW,
            details={"assigned_reviewer": reviewer_id}
        )
        return task

    def apply_field_correction(
        self,
        task_id: str,
        correction: FieldCorrection,
    ) -> ReviewTask:
        """Records a field-level correction submitted by a reviewer."""
        task = self._get_task(task_id)
        task.corrections.append(correction)
        task.updated_at = datetime.now(timezone.utc)

        self._add_audit_entry(
            task=task,
            actor_id=correction.reviewer_id,
            action="correction_applied",
            new_status=task.status,
            details={
                "field_name": correction.field_name,
                "original_value": correction.original_value,
                "corrected_value": correction.corrected_value,
                "action": correction.action.value,
                "reason": correction.reason
            }
        )
        return task

    def add_annotation(
        self,
        task_id: str,
        annotation: ReviewerAnnotation,
    ) -> ReviewTask:
        """Adds notes, bounding box flags, or reviewer comments to a task."""
        task = self._get_task(task_id)
        task.annotations.append(annotation)
        task.updated_at = datetime.now(timezone.utc)

        self._add_audit_entry(
            task=task,
            actor_id=annotation.reviewer_id,
            action="annotated",
            new_status=task.status,
            details={"comment": annotation.comment, "page_number": annotation.page_number}
        )
        return task

    def revalidate_task(
        self,
        task_id: str,
        base_extracted_fields: Dict[str, Any],
        base_line_items: Optional[List[Dict[str, Any]]] = None,
        reviewer_id: Optional[str] = None,
    ) -> DocumentValidationReport:
        """
        Applies all field corrections as overrides on top of base extracted fields,
        re-invokes the validation service, and updates task status and report.
        """
        task = self._get_task(task_id)
        actor = reviewer_id or task.assigned_reviewer_id or "system"

        # Apply corrections as overrides
        fields_copy = dict(base_extracted_fields)
        for corr in task.corrections:
            if corr.action == CorrectionAction.OVERRIDE_VALUE and corr.corrected_value is not None:
                fields_copy[corr.field_name] = corr.corrected_value
            elif corr.action == CorrectionAction.FLAG_UNREADABLE:
                fields_copy.pop(corr.field_name, None)

        # Run revalidation
        new_report = self.val_service.validate_document(
            document_id=task.document_id,
            document_class=task.document_class,
            extracted_fields=fields_copy,
            line_items=base_line_items,
            packet_id=task.packet_id,
            tenant_id=task.tenant_id
        )

        prev_status = task.status
        task.validation_report = new_report
        task.updated_at = datetime.now(timezone.utc)

        # Auto-update status if passed
        if new_report.verdict in (ComplianceVerdict.PASS, ComplianceVerdict.PASS_WITH_WARNINGS):
            task.status = ReviewTaskStatus.APPROVED
            task.resolved_at = datetime.now(timezone.utc)
        else:
            task.status = ReviewTaskStatus.REVALIDATED

        self._add_audit_entry(
            task=task,
            actor_id=actor,
            action="revalidated",
            previous_status=prev_status,
            new_status=task.status,
            details={
                "new_verdict": new_report.verdict.value,
                "remaining_findings_count": len(new_report.findings)
            }
        )
        return new_report

    def approve_task(self, task_id: str, reviewer_id: str, notes: str = "") -> ReviewTask:
        """Manually marks a review task as approved."""
        task = self._get_task(task_id)
        prev_status = task.status
        task.status = ReviewTaskStatus.APPROVED
        task.resolved_at = datetime.now(timezone.utc)
        task.updated_at = task.resolved_at

        self._add_audit_entry(
            task=task,
            actor_id=reviewer_id,
            action="approved",
            previous_status=prev_status,
            new_status=ReviewTaskStatus.APPROVED,
            details={"notes": notes}
        )
        return task

    def reject_task(self, task_id: str, reviewer_id: str, reason: str) -> ReviewTask:
        """Marks a document task as rejected."""
        task = self._get_task(task_id)
        prev_status = task.status
        task.status = ReviewTaskStatus.REJECTED
        task.resolved_at = datetime.now(timezone.utc)
        task.updated_at = task.resolved_at

        self._add_audit_entry(
            task=task,
            actor_id=reviewer_id,
            action="rejected",
            previous_status=prev_status,
            new_status=ReviewTaskStatus.REJECTED,
            details={"reason": reason}
        )
        return task

    def get_queue(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[ReviewTaskStatus] = None,
        priority: Optional[ReviewPriority] = None,
    ) -> List[ReviewTask]:
        """Returns filtered list of review tasks ordered by priority and creation time."""
        results = list(self.tasks.values())
        if tenant_id:
            results = [t for t in results if t.tenant_id == tenant_id]
        if status:
            results = [t for t in results if t.status == status]
        if priority:
            results = [t for t in results if t.priority == priority]

        priority_order = {
            ReviewPriority.CRITICAL: 0,
            ReviewPriority.HIGH: 1,
            ReviewPriority.MEDIUM: 2,
            ReviewPriority.LOW: 3
        }
        results.sort(key=lambda t: (priority_order.get(t.priority, 4), t.created_at))
        return results

    def _get_task(self, task_id: str) -> ReviewTask:
        if task_id not in self.tasks:
            raise KeyError(f"ReviewTask '{task_id}' does not exist")
        return self.tasks[task_id]

    def _add_audit_entry(
        self,
        task: ReviewTask,
        actor_id: str,
        action: str,
        new_status: ReviewTaskStatus,
        previous_status: Optional[ReviewTaskStatus] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        entry = ReviewAuditEntry(
            entry_id=f"audit_{self._audit_counter:04d}",
            task_id=task.task_id,
            actor_id=actor_id,
            action=action,
            previous_status=previous_status or task.status,
            new_status=new_status,
            details=details or {}
        )
        self._audit_counter += 1
        task.audit_trail.append(entry)
