"""
DocuForge AI — Cross-Document Reconciliation Test Suite
Phase 7D: Unit and integration tests covering:
  - Cross-document PAN corroboration across ID cards and commercial documents
  - Name similarity with honorific stripping and non-fraud manual review triggers
  - GSTIN embedded PAN vs Organization PAN alignment
  - Bank Account and IFSC remittance corroboration
  - Address PIN code corroboration
  - Duplicate invoice detection across multi-document packets
  - Commercial three-way matching (Invoice vs PO vs Delivery Receipt)
"""

from decimal import Decimal
import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ReconciliationMatchLevel,
)
from validation.reconciliation_rules import (
    reconcile_pan_across_documents,
    reconcile_names_across_documents,
    reconcile_gstin_pan_alignment,
    reconcile_bank_details,
    reconcile_address_pincodes,
    detect_duplicate_invoices_in_packet,
    reconcile_three_way_match,
)


class TestPANReconciliation:
    """Tests PAN corroboration across documents in a packet."""

    def test_pan_corroboration_exact_match(self):
        match_lvl, findings = reconcile_pan_across_documents(
            pan_doc_a="ABCPS1234F",
            doc_id_a="doc_pan_card",
            pan_doc_b="ABCPS1234F",
            doc_id_b="doc_invoice_01"
        )
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH
        assert len(findings) == 0

    def test_pan_corroboration_mismatch_fails_critically(self):
        match_lvl, findings = reconcile_pan_across_documents(
            pan_doc_a="ABCPS1234F",
            doc_id_a="doc_pan_card",
            pan_doc_b="XYZPS9999K",
            doc_id_b="doc_invoice_01"
        )
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert len(findings) == 1
        assert findings[0].diagnostic_code == "ERR_XDOC_PAN_MISMATCH"
        assert findings[0].severity == ValidationSeverity.CRITICAL

    def test_pan_missing_in_one_document_insufficient_evidence(self):
        match_lvl, findings = reconcile_pan_across_documents(
            pan_doc_a="ABCPS1234F",
            doc_id_a="doc_pan_card",
            pan_doc_b=None,
            doc_id_b="doc_invoice_01"
        )
        assert match_lvl == ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE
        assert findings[0].diagnostic_code == "INFO_PAN_NOT_PRESENT_IN_BOTH_DOCS"


class TestNameReconciliation:
    """Tests name matching, honorific stripping, and non-fraud manual review triggers."""

    def test_name_exact_match(self):
        match_lvl, findings = reconcile_names_across_documents(
            name_doc_a="Vikram Sharma",
            doc_id_a="doc_id_01",
            name_doc_b="Vikram Sharma",
            doc_id_b="doc_id_02"
        )
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH
        assert len(findings) == 0

    def test_name_normalized_match_stripping_honorifics(self):
        match_lvl, findings = reconcile_names_across_documents(
            name_doc_a="Dr. Vikram Sharma",
            doc_id_a="doc_id_01",
            name_doc_b="Shri Vikram Sharma",
            doc_id_b="doc_id_02"
        )
        assert match_lvl == ReconciliationMatchLevel.NORMALIZED_MATCH
        assert len(findings) == 0

    def test_name_possible_match_triggers_manual_review(self):
        # Middle initial variation: "Vikram Sharma" vs "Vikram K. Sharma" (similarity ~0.89 in [0.80, 0.95))
        match_lvl, findings = reconcile_names_across_documents(
            name_doc_a="Vikram Sharma",
            doc_id_a="doc_id_01",
            name_doc_b="Vikram K. Sharma",
            doc_id_b="doc_id_02"
        )
        assert match_lvl == ReconciliationMatchLevel.POSSIBLE_MATCH
        assert len(findings) == 1
        assert findings[0].diagnostic_code == "WARN_NAME_POSSIBLE_MATCH_REVIEW"
        assert findings[0].severity == ValidationSeverity.WARNING

    def test_name_significant_mismatch_escalates_to_review(self):
        match_lvl, findings = reconcile_names_across_documents(
            name_doc_a="Vikram Sharma",
            doc_id_a="doc_id_01",
            name_doc_b="Ramesh Kumar",
            doc_id_b="doc_id_02"
        )
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert len(findings) == 1
        assert findings[0].diagnostic_code == "ERR_XDOC_NAME_MISMATCH"
        assert findings[0].severity == ValidationSeverity.ERROR


class TestGSTINAndBankReconciliation:
    """Tests GSTIN vs PAN alignment and Bank details corroboration."""

    def test_gstin_embedded_pan_matches(self):
        gstin = "27ABCDE1234F1Z5"
        pan = "ABCDE1234F"
        match_lvl, findings = reconcile_gstin_pan_alignment(gstin, pan)
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH
        assert len(findings) == 0

    def test_gstin_embedded_pan_mismatch(self):
        gstin = "27ABCDE1234F1Z5"
        pan = "XYZDE9876K"
        match_lvl, findings = reconcile_gstin_pan_alignment(gstin, pan)
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert any(f.diagnostic_code == "ERR_GSTIN_PAN_MISALIGNMENT" for f in findings)

    def test_bank_details_match(self):
        match_lvl, findings = reconcile_bank_details(
            account_doc_a="123456789012",
            ifsc_doc_a="HDFC0001234",
            doc_id_a="doc_invoice",
            account_doc_b="123456789012",
            ifsc_doc_b="HDFC0001234",
            doc_id_b="doc_statement"
        )
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH
        assert len(findings) == 0

    def test_bank_account_mismatch(self):
        match_lvl, findings = reconcile_bank_details(
            account_doc_a="123456789012",
            ifsc_doc_a="HDFC0001234",
            doc_id_a="doc_invoice",
            account_doc_b="987654321098",
            ifsc_doc_b="HDFC0001234",
            doc_id_b="doc_statement"
        )
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert any(f.diagnostic_code == "ERR_BANK_ACCOUNT_MISMATCH" for f in findings)


class TestAddressAndDuplicateInvoices:
    """Tests address PIN code corroboration and duplicate invoice detection."""

    def test_address_pincode_match(self):
        match_lvl, findings = reconcile_address_pincodes("560001", "doc_aadhaar", "560001", "doc_invoice")
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH

    def test_address_pincode_mismatch_emits_warning(self):
        match_lvl, findings = reconcile_address_pincodes("560001", "doc_aadhaar", "110001", "doc_invoice")
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert any(f.diagnostic_code == "WARN_ADDRESS_PIN_MISMATCH" for f in findings)

    def test_duplicate_invoice_detection_across_packet(self):
        invoices = [
            {"document_id": "doc_inv_01", "supplier_gstin": "27ABCDE1234F1Z5", "invoice_number": "INV-2026-001", "total_amount": "1000.00"},
            {"document_id": "doc_inv_02", "supplier_gstin": "27ABCDE1234F1Z5", "invoice_number": "INV-2026-001", "total_amount": "1000.00"}
        ]
        findings = detect_duplicate_invoices_in_packet(invoices, packet_id="pkt_999")
        assert len(findings) == 1
        assert findings[0].diagnostic_code == "ERR_DUPLICATE_INVOICE_IN_PACKET"
        assert findings[0].severity == ValidationSeverity.CRITICAL


class TestThreeWayMatching:
    """Tests three-way commercial reconciliation (Invoice vs PO vs Delivery)."""

    def test_three_way_match_success(self):
        inv = {"document_id": "inv_01", "total_amount": "5000.00", "total_quantity": "50"}
        po = {"document_id": "po_01", "total_amount": "5000.00"}
        dr = {"document_id": "dr_01", "received_quantity": "50"}
        match_lvl, findings = reconcile_three_way_match(inv, purchase_order=po, delivery_receipt=dr)
        assert match_lvl == ReconciliationMatchLevel.EXACT_MATCH
        assert len(findings) == 0

    def test_three_way_match_invoice_exceeds_po(self):
        inv = {"document_id": "inv_01", "total_amount": "6000.00", "total_quantity": "50"}
        po = {"document_id": "po_01", "total_amount": "5000.00"}
        match_lvl, findings = reconcile_three_way_match(inv, purchase_order=po)
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert any(f.diagnostic_code == "ERR_INVOICE_EXCEEDS_PO_AMOUNT" for f in findings)

    def test_three_way_match_invoice_quantity_exceeds_delivery(self):
        inv = {"document_id": "inv_01", "total_amount": "5000.00", "total_quantity": "60"}
        dr = {"document_id": "dr_01", "received_quantity": "50"}
        match_lvl, findings = reconcile_three_way_match(inv, delivery_receipt=dr)
        assert match_lvl == ReconciliationMatchLevel.MISMATCH
        assert any(f.diagnostic_code == "ERR_INVOICE_QTY_EXCEEDS_DELIVERY" for f in findings)
