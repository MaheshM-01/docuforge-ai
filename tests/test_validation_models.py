"""
DocuForge AI — Validation Domain Models Test Suite
Phase 7B Step 1: Tests for validation enums, domain models, immutability,
timezone awareness, Decimal precision serialization, confidence constraints,
ambiguity preservation, and PII masking rejection safeguards.
"""

from datetime import datetime, timezone, timedelta
from decimal import Decimal
import json
import pytest
from pydantic import ValidationError

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ReconciliationMatchLevel,
    NodeRegistrationStatus,
    ValidationContext,
    ValidationFinding,
    RuleExecutionResult,
    FieldValidationResult,
    CrossFieldValidationResult,
    DocumentValidationReport,
    PacketReconciliationReport,
)


class TestValidationEnums:
    """Verifies enum values and integrity."""

    def test_validation_severity_values(self):
        assert [e.value for e in ValidationSeverity] == ["info", "warning", "error", "critical"]

    def test_validation_status_values(self):
        expected = ["valid", "invalid", "warning", "ambiguous", "insufficient_evidence", "not_checked", "error"]
        assert [e.value for e in ValidationStatus] == expected

    def test_compliance_verdict_values(self):
        expected = ["pass", "pass_with_warnings", "fail", "manual_review", "insufficient_evidence"]
        assert [e.value for e in ComplianceVerdict] == expected

    def test_reconciliation_match_level_values(self):
        expected = ["exact_match", "normalized_match", "possible_match", "mismatch", "insufficient_evidence"]
        assert [e.value for e in ReconciliationMatchLevel] == expected

    def test_node_registration_status_values(self):
        expected = ["added", "already_exists_identical", "rejected_conflict"]
        assert [e.value for e in NodeRegistrationStatus] == expected


class TestValidationContext:
    """Tests ValidationContext model validation and behaviors."""

    def test_valid_context_construction(self):
        ctx = ValidationContext(
            document_id="doc_inv_001",
            packet_id="pkt_999",
            tenant_id="tenant_alpha",
            document_class="invoice",
            policy_version="1.0.0",
            metadata={"source": "api_upload"}
        )
        assert ctx.document_id == "doc_inv_001"
        assert ctx.packet_id == "pkt_999"
        assert ctx.tenant_id == "tenant_alpha"
        assert ctx.document_class == "invoice"
        assert ctx.execution_timestamp.tzinfo is not None
        assert ctx.policy_version == "1.0.0"
        assert ctx.metadata["source"] == "api_upload"

    def test_context_empty_document_id_rejected(self):
        with pytest.raises(ValidationError):
            ValidationContext(document_id="   ", document_class="invoice")

    def test_context_empty_document_class_rejected(self):
        with pytest.raises(ValidationError):
            ValidationContext(document_id="doc_01", document_class="")

    def test_context_invalid_semver_rejected(self):
        with pytest.raises(ValidationError):
            ValidationContext(document_id="doc_01", document_class="invoice", policy_version="v1.0")

    def test_context_naive_timestamp_auto_attached_utc(self):
        naive = datetime(2026, 11, 22, 10, 0, 0)
        ctx = ValidationContext(
            document_id="doc_01",
            document_class="invoice",
            execution_timestamp=naive
        )
        assert ctx.execution_timestamp.tzinfo == timezone.utc


class TestValidationFinding:
    """Tests ValidationFinding immutability, Decimal variance, and PII guards."""

    def test_valid_finding_construction(self):
        finding = ValidationFinding(
            finding_id="fnd_0001",
            rule_id="RULE_FIELD_PAN_SYNTAX",
            rule_version="1.0.0",
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_PAN_CATEGORY_MISMATCH",
            human_readable_message="4th character of PAN indicates Company, expected Individual",
            document_id="doc_pan_001",
            page_number=1,
            entity_id="ent_pan_01",
            evidence_references=["ev_box_01"],
            masked_display_value="XXXXX1234X",
            expected_value="P",
            observed_value="C",
            variance=Decimal("0.00"),
            remediation_guidance="Request individual PAN card from applicant"
        )
        assert finding.finding_id == "fnd_0001"
        assert finding.severity == ValidationSeverity.ERROR
        assert finding.status == ValidationStatus.INVALID
        assert finding.page_number == 1
        assert finding.variance == Decimal("0.00")
        assert finding.timestamp.tzinfo is not None

    def test_finding_immutability(self):
        finding = ValidationFinding(
            finding_id="fnd_0002",
            rule_id="RULE_BIZ_INVOICE_TOTAL_MATH",
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_TOTAL_MISMATCH",
            human_readable_message="Invoice total does not equal subtotal + tax",
            document_id="doc_inv_001",
            variance=Decimal("50.00")
        )
        with pytest.raises(ValidationError):
            finding.variance = Decimal("100.00")  # Frozen model

    def test_finding_decimal_variance_preserves_precision_in_json(self):
        finding = ValidationFinding(
            finding_id="fnd_0003",
            rule_id="RULE_BIZ_MATH",
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.WARNING,
            diagnostic_code="WARN_ROUNDING",
            human_readable_message="Slight rounding variance",
            document_id="doc_inv_001",
            variance=Decimal("145000.5500")
        )
        raw_json = finding.model_dump_json()
        data = json.loads(raw_json)
        # variance must be serialized as string to avoid floating-point representation drift
        assert data["variance"] == "145000.5500"

    def test_finding_rejects_unmasked_aadhaar_in_message(self):
        with pytest.raises(ValidationError, match="Raw unmasked 12-digit Aadhaar number is strictly prohibited"):
            ValidationFinding(
                finding_id="fnd_0004",
                rule_id="RULE_AADHAAR",
                severity=ValidationSeverity.CRITICAL,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_AADHAAR",
                human_readable_message="Found invalid Aadhaar 987654321098 in box",
                document_id="doc_01"
            )

    def test_finding_rejects_unmasked_aadhaar_in_observed_value(self):
        with pytest.raises(ValidationError, match="Raw unmasked 12-digit Aadhaar number is strictly prohibited"):
            ValidationFinding(
                finding_id="fnd_0005",
                rule_id="RULE_AADHAAR",
                severity=ValidationSeverity.CRITICAL,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_AADHAAR",
                human_readable_message="Aadhaar checksum failed",
                document_id="doc_01",
                observed_value="9876 5432 1098"
            )

    def test_finding_accepts_masked_aadhaar(self):
        finding = ValidationFinding(
            finding_id="fnd_0006",
            rule_id="RULE_AADHAAR",
            severity=ValidationSeverity.INFO,
            status=ValidationStatus.VALID,
            diagnostic_code="INFO_AADHAAR_MASKED",
            human_readable_message="Aadhaar verified with masked value XXXXXXXX1098",
            document_id="doc_01",
            masked_display_value="XXXXXXXX1098"
        )
        assert finding.masked_display_value == "XXXXXXXX1098"

    def test_finding_rejects_invalid_page_number(self):
        with pytest.raises(ValidationError):
            ValidationFinding(
                finding_id="fnd_0007",
                rule_id="RULE_TEST",
                severity=ValidationSeverity.INFO,
                status=ValidationStatus.VALID,
                diagnostic_code="INFO",
                human_readable_message="Test",
                document_id="doc_01",
                page_number=0  # ge=1 required
            )


class TestRuleAndFieldResults:
    """Tests RuleExecutionResult, FieldValidationResult, CrossFieldValidationResult."""

    def test_rule_execution_result_confidence_defaults_none(self):
        res = RuleExecutionResult(
            rule_id="RULE_FIELD_PAN_SYNTAX",
            rule_version="1.0.0",
            status=ValidationStatus.VALID
        )
        assert res.confidence is None  # Strictly uncalibrated None
        assert res.findings == []

    def test_rule_execution_result_with_calibrated_confidence(self):
        res = RuleExecutionResult(
            rule_id="RULE_FIELD_PAN_SYNTAX",
            status=ValidationStatus.VALID,
            confidence=0.985
        )
        assert res.confidence == 0.985

    def test_rule_execution_result_rejects_out_of_bound_confidence(self):
        with pytest.raises(ValidationError):
            RuleExecutionResult(
                rule_id="RULE_TEST",
                status=ValidationStatus.VALID,
                confidence=1.5  # must be <= 1.0
            )

    def test_field_validation_result_ambiguity_preservation(self):
        res = FieldValidationResult(
            field_name="invoice_date",
            status=ValidationStatus.AMBIGUOUS,
            normalized_value=["2023-05-06", "2023-06-05"],
            evidence_references=["ocr_tok_01", "ocr_tok_02"]
        )
        assert res.status == ValidationStatus.AMBIGUOUS
        assert len(res.normalized_value) == 2
        assert res.confidence is None

    def test_cross_field_validation_result_decimal_variance(self):
        res = CrossFieldValidationResult(
            rule_id="RULE_BIZ_INVOICE_TOTAL_MATH",
            status=ValidationStatus.INVALID,
            field_references=["subtotal_amount", "tax_amount", "total_amount"],
            variance=Decimal("150.75")
        )
        assert res.variance == Decimal("150.75")
        raw = res.model_dump_json()
        assert json.loads(raw)["variance"] == "150.75"


class TestReportsSerialization:
    """Tests DocumentValidationReport and PacketReconciliationReport."""

    def test_document_validation_report_lifecycle(self):
        finding = ValidationFinding(
            finding_id="fnd_01",
            rule_id="RULE_01",
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.WARNING,
            diagnostic_code="WARN_DATE",
            human_readable_message="Ambiguous date",
            document_id="doc_001"
        )
        now = datetime.now(timezone.utc)
        report = DocumentValidationReport(
            document_id="doc_001",
            execution_id="exec_999",
            verdict=ComplianceVerdict.PASS_WITH_WARNINGS,
            findings=[finding],
            rule_execution_summary={"total": 1, "passed": 0, "warnings": 1},
            start_timestamp=now,
            completion_timestamp=now + timedelta(milliseconds=15)
        )
        assert report.verdict == ComplianceVerdict.PASS_WITH_WARNINGS
        assert len(report.findings) == 1
        assert report.start_timestamp.tzinfo is not None

        # Round-trip JSON test
        dumped = report.model_dump_json()
        loaded = DocumentValidationReport.model_validate_json(dumped)
        assert loaded.document_id == "doc_001"
        assert loaded.verdict == ComplianceVerdict.PASS_WITH_WARNINGS

    def test_packet_reconciliation_report(self):
        report = PacketReconciliationReport(
            packet_id="pkt_alpha_01",
            tenant_id="tenant_fintech",
            document_references=["doc_001", "doc_002"],
            match_level=ReconciliationMatchLevel.NORMALIZED_MATCH,
            verdict=ComplianceVerdict.PASS
        )
        assert report.packet_id == "pkt_alpha_01"
        assert report.tenant_id == "tenant_fintech"
        assert report.match_level == ReconciliationMatchLevel.NORMALIZED_MATCH
        assert report.verdict == ComplianceVerdict.PASS
        assert len(report.document_references) == 2
