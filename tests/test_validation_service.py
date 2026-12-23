"""
DocuForge AI — Master Validation & Reconciliation Service Test Suite
Phase 7F: End-to-end integration tests covering:
  - DocumentValidationService end-to-end invoice and identity validation
  - PacketReconciliationService multi-document packet reconciliation
  - Corroboration across PAN, Aadhaar, and commercial invoices
  - Duplicate invoice detection in packet
  - Error isolation (exceptions caught and converted to error findings)
  - Benchmark performance execution timing
"""

import time
from decimal import Decimal
import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ReconciliationMatchLevel,
)
from validation.service import (
    DocumentValidationService,
    PacketReconciliationService,
)
from nlp.ner_engine import (
    generate_verhoeff_check_digit,
    calculate_gstin_check_digit,
)


class TestDocumentValidationService:
    """Tests end-to-end single-document validation orchestration."""

    def test_valid_invoice_validation_pipeline(self):
        service = DocumentValidationService()
        gstin_prefix = "27ABCPS1234F1Z"
        gstin = gstin_prefix + calculate_gstin_check_digit(gstin_prefix)

        fields = {
            "invoice_number": "INV-2026-001",
            "invoice_date": "2026-01-15",
            "due_date": "2026-02-15",
            "gstin": gstin,
            "pan_number": "ABCPS1234F",
            "subtotal_amount": "1000.00",
            "tax_amount": "180.00",
            "total_amount": "1180.00",
            "currency": "INR"
        }
        lines = [
            {"description": "Service Alpha", "quantity": "1", "unit_price": "1000.00", "total": "1000.00"}
        ]

        report = service.validate_document(
            document_id="doc_inv_101",
            document_class="invoice",
            extracted_fields=fields,
            line_items=lines
        )

        assert report.verdict == ComplianceVerdict.PASS
        assert len(report.findings) == 0
        assert "invoice_totals" in report.business_rule_results
        assert report.rule_execution_summary["critical_count"] == 0

    def test_corrupted_invoice_validation_pipeline(self):
        service = DocumentValidationService()
        fields = {
            "invoice_number": "INV-2026-002",
            "invoice_date": "2026-01-15",
            "pan_number": "INVALID_PAN",
            "subtotal_amount": "1000.00",
            "tax_amount": "180.00",
            "total_amount": "1500.00"  # Arithmetic mismatch (1000 + 180 = 1180 != 1500)
        }

        report = service.validate_document(
            document_id="doc_inv_102",
            document_class="invoice",
            extracted_fields=fields
        )

        assert report.verdict == ComplianceVerdict.FAIL
        assert any(f.diagnostic_code == "ERR_PAN_FORMAT_INVALID" for f in report.findings)
        assert any(f.diagnostic_code == "ERR_INVOICE_TOTAL_MISMATCH" for f in report.findings)

    def test_missing_mandatory_field_causes_failure(self):
        service = DocumentValidationService()
        # Missing total_amount on invoice
        fields = {
            "invoice_number": "INV-003",
            "invoice_date": "2026-01-15"
        }

        report = service.validate_document(
            document_id="doc_inv_103",
            document_class="invoice",
            extracted_fields=fields
        )

        assert report.verdict == ComplianceVerdict.FAIL
        assert any(f.diagnostic_code == "ERR_MANDATORY_FIELD_MISSING" for f in report.findings)

    def test_document_validation_execution_timing(self):
        service = DocumentValidationService()
        fields = {
            "invoice_number": "INV-PERF-01",
            "invoice_date": "2026-01-15",
            "total_amount": "500.00",
            "subtotal_amount": "500.00",
            "tax_amount": "0.00"
        }
        t0 = time.perf_counter()
        report = service.validate_document(
            document_id="doc_perf_01",
            document_class="invoice",
            extracted_fields=fields
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Must execute within reasonable budget (well under 50 ms)
        assert elapsed_ms < 50.0
        assert report.rule_execution_summary["execution_duration_ms"] > 0.0


class TestPacketReconciliationService:
    """Tests multi-document packet reconciliation orchestration."""

    def test_packet_reconciliation_pass_clean(self):
        service = PacketReconciliationService()

        # Build valid Aadhaar
        prefix = "23456789012"
        aadh = prefix + str(generate_verhoeff_check_digit(prefix))

        gstin_p = "27ABCPS1234F1Z"
        gstin = gstin_p + calculate_gstin_check_digit(gstin_p)

        packet_docs = [
            {
                "document_id": "doc_pan",
                "document_class": "pan_card",
                "fields": {"pan_number": "ABCPS1234F", "person_name": "Vikram Sharma"}
            },
            {
                "document_id": "doc_aadhaar",
                "document_class": "aadhaar_card",
                "fields": {"aadhaar_number": aadh, "person_name": "Vikram Sharma"}
            },
            {
                "document_id": "doc_invoice",
                "document_class": "invoice",
                "fields": {
                    "invoice_number": "INV-001",
                    "invoice_date": "2026-01-15",
                    "total_amount": "1000.00",
                    "subtotal_amount": "1000.00",
                    "tax_amount": "0.00",
                    "pan_number": "ABCPS1234F",
                    "gstin": gstin
                }
            }
        ]

        report = service.reconcile_packet(packet_id="pkt_alpha_101", documents=packet_docs)
        assert report.verdict == ComplianceVerdict.PASS
        assert report.match_level == ReconciliationMatchLevel.NORMALIZED_MATCH
        assert len(report.reconciliation_findings) == 0

    def test_packet_reconciliation_pan_mismatch_fails(self):
        service = PacketReconciliationService()
        packet_docs = [
            {
                "document_id": "doc_pan",
                "document_class": "pan_card",
                "fields": {"pan_number": "ABCDE1234F", "person_name": "Vikram Sharma"}
            },
            {
                "document_id": "doc_invoice",
                "document_class": "invoice",
                "fields": {
                    "invoice_number": "INV-001",
                    "invoice_date": "2026-01-15",
                    "total_amount": "1000.00",
                    "subtotal_amount": "1000.00",
                    "tax_amount": "0.00",
                    "pan_number": "XYZDE9999K"  # Differs from PAN card
                }
            }
        ]

        report = service.reconcile_packet(packet_id="pkt_alpha_102", documents=packet_docs)
        assert report.verdict == ComplianceVerdict.FAIL
        assert any(f.diagnostic_code == "ERR_XDOC_PAN_MISMATCH" for f in report.reconciliation_findings)

    def test_packet_duplicate_invoice_detection(self):
        service = PacketReconciliationService()
        packet_docs = [
            {
                "document_id": "doc_inv_A",
                "document_class": "invoice",
                "fields": {
                    "invoice_number": "INV-DUP-999",
                    "invoice_date": "2026-01-15",
                    "total_amount": "5000.00",
                    "subtotal_amount": "5000.00",
                    "tax_amount": "0.00"
                }
            },
            {
                "document_id": "doc_inv_B",
                "document_class": "invoice",
                "fields": {
                    "invoice_number": "INV-DUP-999",  # Duplicate submission!
                    "invoice_date": "2026-01-15",
                    "total_amount": "5000.00",
                    "subtotal_amount": "5000.00",
                    "tax_amount": "0.00"
                }
            }
        ]

        report = service.reconcile_packet(packet_id="pkt_alpha_103", documents=packet_docs)
        assert report.verdict == ComplianceVerdict.FAIL
        assert any(f.diagnostic_code == "ERR_DUPLICATE_INVOICE_IN_PACKET" for f in report.reconciliation_findings)
