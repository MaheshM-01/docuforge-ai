"""
DocuForge AI — Compliance & Decision Engine Test Suite
Phase 7E: Unit and integration tests covering:
  - Explainable outcomes: PASS, PASS_WITH_WARNINGS, FAIL, MANUAL_REVIEW, INSUFFICIENT_EVIDENCE
  - Critical vs Error vs Warning hierarchy
  - Policy configuration (error escalation, pass_with_warnings toggles)
  - Review triggers (name ambiguity, date ambiguity)
  - Legal disclaimer persistence
  - Document and Packet report evaluation
"""

import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ValidationFinding,
    DocumentValidationReport,
    PacketReconciliationReport,
)
from validation.decision_engine import (
    DecisionPolicy,
    ComplianceDecisionEngine,
    STANDARD_LEGAL_DISCLAIMER,
)


def _make_finding(severity: ValidationSeverity, code: str) -> ValidationFinding:
    return ValidationFinding(
        finding_id=f"fnd_{code}",
        rule_id="RULE_TEST",
        severity=severity,
        status=ValidationStatus.INVALID,
        diagnostic_code=code,
        human_readable_message=f"Test message for {code}",
        document_id="doc_test"
    )


class TestComplianceDecisionEngine:
    """Tests compliance decision truth table and policy rules."""

    def test_clean_pass_verdict(self):
        engine = ComplianceDecisionEngine()
        res = engine.evaluate_findings([])
        assert res.verdict == ComplianceVerdict.PASS
        assert res.requires_human_review is False
        assert "zero discrepancies" in res.reason.lower()
        assert res.disclaimer == STANDARD_LEGAL_DISCLAIMER

    def test_pass_with_warnings(self):
        engine = ComplianceDecisionEngine()
        findings = [_make_finding(ValidationSeverity.WARNING, "WARN_TOTAL_ROUNDING_ABSORBED")]
        res = engine.evaluate_findings(findings)
        assert res.verdict == ComplianceVerdict.PASS_WITH_WARNINGS
        assert res.warning_count == 1
        assert res.critical_count == 0

    def test_critical_finding_causes_hard_fail(self):
        engine = ComplianceDecisionEngine()
        findings = [
            _make_finding(ValidationSeverity.WARNING, "WARN_ROUNDING"),
            _make_finding(ValidationSeverity.CRITICAL, "ERR_INVOICE_TOTAL_MISMATCH")
        ]
        res = engine.evaluate_findings(findings)
        assert res.verdict == ComplianceVerdict.FAIL
        assert res.critical_count == 1
        assert "ERR_INVOICE_TOTAL_MISMATCH" in res.primary_diagnostic_codes

    def test_error_escalation_to_fail(self):
        # Default policy escalates ERROR -> FAIL
        engine = ComplianceDecisionEngine(DecisionPolicy(escalate_errors_to_fail=True))
        findings = [_make_finding(ValidationSeverity.ERROR, "ERR_LINE_ITEM_MATH_MISMATCH")]
        res = engine.evaluate_findings(findings)
        assert res.verdict == ComplianceVerdict.FAIL

    def test_error_escalation_to_manual_review_when_configured(self):
        # Permissive policy routes ERROR -> MANUAL_REVIEW
        engine = ComplianceDecisionEngine(DecisionPolicy(escalate_errors_to_fail=False))
        findings = [_make_finding(ValidationSeverity.ERROR, "ERR_LINE_ITEM_MATH_MISMATCH")]
        res = engine.evaluate_findings(findings)
        assert res.verdict == ComplianceVerdict.MANUAL_REVIEW
        assert res.requires_human_review is True

    def test_mandatory_review_trigger_routes_to_manual_review(self):
        engine = ComplianceDecisionEngine()
        # Name similarity warning in [0.80, 0.95) must trigger manual review, not pass_with_warnings
        findings = [_make_finding(ValidationSeverity.WARNING, "WARN_NAME_POSSIBLE_MATCH_REVIEW")]
        res = engine.evaluate_findings(findings)
        assert res.verdict == ComplianceVerdict.MANUAL_REVIEW
        assert res.requires_human_review is True
        assert "WARN_NAME_POSSIBLE_MATCH_REVIEW" in res.primary_diagnostic_codes

    def test_insufficient_evidence_verdict(self):
        engine = ComplianceDecisionEngine()
        res = engine.evaluate_findings([], has_insufficient_evidence=True)
        assert res.verdict == ComplianceVerdict.INSUFFICIENT_EVIDENCE
        assert res.requires_human_review is True

    def test_evaluate_document_report_updates_verdict(self):
        engine = ComplianceDecisionEngine()
        finding = _make_finding(ValidationSeverity.CRITICAL, "ERR_PAN_FORMAT_INVALID")
        report = DocumentValidationReport(
            document_id="doc_pan_01",
            execution_id="exec_001",
            verdict=ComplianceVerdict.PASS,  # Initial placeholder
            findings=[finding]
        )
        res = engine.evaluate_document_report(report)
        assert res.verdict == ComplianceVerdict.FAIL
        assert report.verdict == ComplianceVerdict.FAIL

    def test_evaluate_packet_report_updates_verdict(self):
        engine = ComplianceDecisionEngine()
        finding = _make_finding(ValidationSeverity.WARNING, "WARN_NAME_POSSIBLE_MATCH_REVIEW")
        packet_report = PacketReconciliationReport(
            packet_id="pkt_001",
            reconciliation_findings=[finding],
            verdict=ComplianceVerdict.PASS
        )
        res = engine.evaluate_packet_report(packet_report)
        assert res.verdict == ComplianceVerdict.MANUAL_REVIEW
        assert packet_report.verdict == ComplianceVerdict.MANUAL_REVIEW
