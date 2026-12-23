"""
Universal AI Document Intelligence Platform — Compliance & Decision Engine
Phase 7E: Synthesizes validation findings, business discrepancies, and cross-document reconciliation
into explainable compliance decisions:
  - PASS: All mandatory rules executed and passed; zero critical, error, or warning findings.
  - PASS_WITH_WARNINGS: Zero critical/error findings; one or more non-blocking warnings.
  - FAIL: One or more CRITICAL or ERROR findings present.
  - MANUAL_REVIEW: Findings fall in review window (e.g. name similarity 0.85, conflicting DOBs).
  - INSUFFICIENT_EVIDENCE: Essential data, mandatory pages, or legible quality missing.
Legal disclaimer: Automated analytical engine output strictly decoupled from statutory certification.
"""

from typing import Optional, List, Dict, Any, Set
from pydantic import BaseModel, Field, ConfigDict

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ReconciliationMatchLevel,
    ValidationFinding,
    DocumentValidationReport,
    PacketReconciliationReport,
)


STANDARD_LEGAL_DISCLAIMER = (
    "DocuForge AI is an automated document validation and reconciliation analysis engine. "
    "Output decisions and findings do not constitute legal, statutory, or regulatory compliance certification."
)


class DecisionPolicy(BaseModel):
    """Configurable evaluation policy thresholds and escalation rules."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    policy_name: str = "standard_compliance"
    allow_pass_with_warnings: bool = True
    escalate_errors_to_fail: bool = True  # True: ERROR -> FAIL; False: ERROR -> MANUAL_REVIEW
    min_confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    critical_fields: List[str] = Field(
        default_factory=lambda: ["pan_number", "aadhaar_number", "total_amount", "gstin"]
    )
    mandatory_review_codes: Set[str] = Field(
        default_factory=lambda: {
            "WARN_NAME_POSSIBLE_MATCH_REVIEW",
            "ERR_XDOC_NAME_MISMATCH",
            "WARN_AMBIGUOUS_DATE",
            "WARN_FUTURE_DOCUMENT_DATE",
        }
    )


class DecisionEvaluationResult(BaseModel):
    """Explainable compliance outcome with structured diagnostics."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    verdict: ComplianceVerdict
    reason: str
    primary_diagnostic_codes: List[str] = Field(default_factory=list)
    critical_count: int = 0
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    requires_human_review: bool = False
    disclaimer: str = STANDARD_LEGAL_DISCLAIMER


class ComplianceDecisionEngine:
    """
    Deterministic decision engine evaluating findings against configured policies.
    Guarantees no silent suppression of failed rules and produces root-cause explanations.
    """

    def __init__(self, policy: Optional[DecisionPolicy] = None):
        self.policy = policy or DecisionPolicy()

    def evaluate_findings(
        self,
        findings: List[ValidationFinding],
        has_insufficient_evidence: bool = False,
    ) -> DecisionEvaluationResult:
        """Evaluates a collection of findings and emits an explainable verdict."""
        crit_codes = []
        err_codes = []
        warn_codes = []
        info_codes = []
        review_triggered = False

        for f in findings:
            code = f.diagnostic_code
            if f.severity == ValidationSeverity.CRITICAL:
                crit_codes.append(code)
            elif f.severity == ValidationSeverity.ERROR:
                err_codes.append(code)
            elif f.severity == ValidationSeverity.WARNING:
                warn_codes.append(code)
            elif f.severity == ValidationSeverity.INFO:
                info_codes.append(code)

            if code in self.policy.mandatory_review_codes:
                review_triggered = True

        critical_count = len(crit_codes)
        error_count = len(err_codes)
        warning_count = len(warn_codes)
        info_count = len(info_codes)

        # 1. Critical findings -> Hard FAIL
        if critical_count > 0:
            return DecisionEvaluationResult(
                verdict=ComplianceVerdict.FAIL,
                reason=f"Validation failed due to {critical_count} critical rule violation(s): {', '.join(crit_codes[:3])}",
                primary_diagnostic_codes=crit_codes[:5],
                critical_count=critical_count,
                error_count=error_count,
                warning_count=warning_count,
                info_count=info_count,
                requires_human_review=False
            )

        # 2. Error findings -> FAIL or MANUAL_REVIEW depending on policy
        if error_count > 0:
            if self.policy.escalate_errors_to_fail:
                verdict = ComplianceVerdict.FAIL
                reason = f"Validation failed due to {error_count} rule error(s): {', '.join(err_codes[:3])}"
                review = False
            else:
                verdict = ComplianceVerdict.MANUAL_REVIEW
                reason = f"Escalated to manual review due to {error_count} rule error(s): {', '.join(err_codes[:3])}"
                review = True

            return DecisionEvaluationResult(
                verdict=verdict,
                reason=reason,
                primary_diagnostic_codes=err_codes[:5],
                critical_count=critical_count,
                error_count=error_count,
                warning_count=warning_count,
                info_count=info_count,
                requires_human_review=review
            )

        # 3. Explicit Review Triggers (e.g. name similarity 0.85 or ambiguous critical dates)
        if review_triggered:
            matching_review_codes = [c for c in warn_codes if c in self.policy.mandatory_review_codes]
            return DecisionEvaluationResult(
                verdict=ComplianceVerdict.MANUAL_REVIEW,
                reason=f"Escalated to human review due to ambiguity/discrepancy triggers: {', '.join(matching_review_codes)}",
                primary_diagnostic_codes=matching_review_codes,
                critical_count=critical_count,
                error_count=error_count,
                warning_count=warning_count,
                info_count=info_count,
                requires_human_review=True
            )

        # 4. Insufficient Evidence
        if has_insufficient_evidence:
            return DecisionEvaluationResult(
                verdict=ComplianceVerdict.INSUFFICIENT_EVIDENCE,
                reason="Mandatory verification evidence or context is missing from submitted document packet",
                primary_diagnostic_codes=["ERR_INSUFFICIENT_EVIDENCE"],
                critical_count=critical_count,
                error_count=error_count,
                warning_count=warning_count,
                info_count=info_count,
                requires_human_review=True
            )

        # 5. Warnings Present
        if warning_count > 0:
            verdict = ComplianceVerdict.PASS_WITH_WARNINGS if self.policy.allow_pass_with_warnings else ComplianceVerdict.MANUAL_REVIEW
            return DecisionEvaluationResult(
                verdict=verdict,
                reason=f"Passed with {warning_count} non-blocking warning(s): {', '.join(warn_codes[:3])}",
                primary_diagnostic_codes=warn_codes[:5],
                critical_count=critical_count,
                error_count=error_count,
                warning_count=warning_count,
                info_count=info_count,
                requires_human_review=not self.policy.allow_pass_with_warnings
            )

        # 6. Clean PASS
        return DecisionEvaluationResult(
            verdict=ComplianceVerdict.PASS,
            reason="All mandatory validation and reconciliation rules executed successfully with zero discrepancies",
            primary_diagnostic_codes=[],
            critical_count=0,
            error_count=0,
            warning_count=0,
            info_count=info_count,
            requires_human_review=False
        )

    def evaluate_document_report(self, report: DocumentValidationReport) -> DecisionEvaluationResult:
        """Evaluates an individual document report and updates its verdict."""
        has_insufficient = any(f.status == ValidationStatus.INSUFFICIENT_EVIDENCE for f in report.findings)
        res = self.evaluate_findings(report.findings, has_insufficient_evidence=has_insufficient)
        report.verdict = res.verdict
        return res

    def evaluate_packet_report(self, report: PacketReconciliationReport) -> DecisionEvaluationResult:
        """Evaluates cross-document reconciliation report findings and updates its verdict."""
        all_findings = list(report.reconciliation_findings)
        has_insufficient = (report.match_level == ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE)
        res = self.evaluate_findings(all_findings, has_insufficient_evidence=has_insufficient)
        report.verdict = res.verdict
        return res
