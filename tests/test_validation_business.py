"""
DocuForge AI — Cross-Field Business Validation Test Suite
Phase 7C: Unit and integration tests covering:
  - Invoice grand total reconciliation with Decimal tolerances
  - Line-item multiplication and aggregate summation
  - Duplicate line item detection
  - Intra-state vs Inter-state GST component split consistency
  - Chronological date ordering (Due Date >= Invoice Date, future date guards)
  - Accounting adjustment support (Credit Notes, Refunds, Negative Return lines)
"""

from decimal import Decimal
from datetime import date, timedelta
import pytest

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
)
from validation.config import ValidationConfig
from validation.business_rules import (
    reconcile_invoice_totals,
    reconcile_line_items,
    reconcile_gst_tax_split,
    reconcile_chronological_dates,
)


class TestInvoiceTotalReconciliation:
    """Tests invoice total = subtotal + tax - discount reconciliation."""

    def test_invoice_total_perfect_match(self):
        res = reconcile_invoice_totals(
            subtotal=Decimal("1000.00"),
            tax_amount=Decimal("180.00"),
            discount_amount=Decimal("50.00"),
            total_amount=Decimal("1130.00")
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 0

    def test_invoice_total_within_allowable_tolerance_passes_with_info(self):
        # 1000 + 180 - 50 = 1130.00; total extracted as 1130.03 (discrepancy 0.03 <= 0.05 tolerance)
        res = reconcile_invoice_totals(
            subtotal="1000.00",
            tax_amount="180.00",
            discount_amount="50.00",
            total_amount="1130.03"
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 1
        assert res.findings[0].diagnostic_code == "INFO_TOTAL_ROUNDING_ABSORBED"
        assert res.findings[0].severity == ValidationSeverity.INFO

    def test_invoice_total_exceeding_tolerance_fails_critically(self):
        # Discrepancy = 50.00 > 0.05
        res = reconcile_invoice_totals(
            subtotal="1000.00",
            tax_amount="180.00",
            discount_amount="0.00",
            total_amount="1230.00"  # Expected 1180.00
        )
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_INVOICE_TOTAL_MISMATCH" for f in res.findings)
        assert res.findings[0].severity == ValidationSeverity.CRITICAL
        assert res.variance == Decimal("50.00")

    def test_invoice_total_missing_data_insufficient_evidence(self):
        res = reconcile_invoice_totals(subtotal=None, tax_amount="50.00", total_amount="1000.00")
        assert res.status == ValidationStatus.INSUFFICIENT_EVIDENCE
        assert res.findings[0].diagnostic_code == "ERR_TOTALS_INSUFFICIENT_EVIDENCE"

    def test_credit_note_negative_reconciliation(self):
        # Subtotal -500 + Tax -90 - Discount 0 = Total -590
        res = reconcile_invoice_totals(
            subtotal=Decimal("-500.00"),
            tax_amount=Decimal("-90.00"),
            discount_amount=Decimal("0.00"),
            total_amount=Decimal("-590.00"),
            document_class="credit_note"
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 0


class TestLineItemReconciliation:
    """Tests line item multiplication, summation, and duplicate detection."""

    def test_valid_line_items_summation(self):
        lines = [
            {"description": "Item Alpha", "quantity": "2", "unit_price": "100.00", "discount": "0.00", "total": "200.00"},
            {"description": "Item Beta", "quantity": "3", "unit_price": "50.00", "discount": "10.00", "total": "140.00"}
        ]
        res = reconcile_line_items(lines, expected_subtotal=Decimal("340.00"))
        assert res.status == ValidationStatus.VALID

    def test_line_item_math_mismatch(self):
        lines = [
            {"description": "Item Alpha", "quantity": "2", "unit_price": "100.00", "discount": "0.00", "total": "250.00"}  # Expected 200
        ]
        res = reconcile_line_items(lines, expected_subtotal=Decimal("200.00"))
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_LINE_ITEM_MATH_MISMATCH" for f in res.findings)

    def test_line_items_sum_does_not_match_subtotal(self):
        lines = [
            {"description": "Item A", "quantity": "1", "unit_price": "100.00", "total": "100.00"}
        ]
        # Expected subtotal 150 vs calculated 100
        res = reconcile_line_items(lines, expected_subtotal=Decimal("150.00"))
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_LINE_ITEM_SUBTOTAL_MISMATCH" for f in res.findings)

    def test_duplicate_line_items_emits_warning(self):
        lines = [
            {"description": "Consulting Hour", "quantity": "1", "unit_price": "5000.00", "total": "5000.00"},
            {"description": "Consulting Hour", "quantity": "1", "unit_price": "5000.00", "total": "5000.00"}
        ]
        res = reconcile_line_items(lines, expected_subtotal=Decimal("10000.00"))
        assert any(f.diagnostic_code == "WARN_DUPLICATE_LINE_ITEM" for f in res.findings)

    def test_return_line_item_with_negative_quantity(self):
        lines = [
            {"description": "New Item", "quantity": "2", "unit_price": "100.00", "total": "200.00"},
            {"description": "Return Item", "quantity": "-1", "unit_price": "50.00", "total": "-50.00"}
        ]
        res = reconcile_line_items(lines, expected_subtotal=Decimal("150.00"))
        assert res.status == ValidationStatus.VALID

    def test_zero_quantity_line_item_supported(self):
        lines = [
            {"description": "Promotional Zero-Fee Item", "quantity": "0", "unit_price": "100.00", "total": "0.00"},
            {"description": "Standard Item", "quantity": "2", "unit_price": "50.00", "total": "100.00"}
        ]
        res = reconcile_line_items(lines, expected_subtotal=Decimal("100.00"))
        assert res.status == ValidationStatus.VALID
        assert not any(f.diagnostic_code == "ERR_LINE_ITEM_MATH_MISMATCH" for f in res.findings)


class TestGSTTaxSplitReconciliation:
    """Tests CGST, SGST, IGST intra-state vs inter-state consistency."""

    def test_intra_state_gst_valid(self):
        res = reconcile_gst_tax_split(
            cgst="90.00",
            sgst="90.00",
            igst="0.00",
            total_tax="180.00",
            supplier_state="Karnataka",
            customer_state="Karnataka"
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 0

    def test_intra_state_gst_unequal_cgst_sgst(self):
        res = reconcile_gst_tax_split(
            cgst="90.00",
            sgst="80.00",
            igst="0.00",
            total_tax="170.00",
            supplier_state="Delhi",
            customer_state="Delhi"
        )
        assert any(f.diagnostic_code == "WARN_CGST_SGST_MISMATCH" for f in res.findings)

    def test_intra_state_with_unexpected_igst(self):
        res = reconcile_gst_tax_split(
            cgst="90.00",
            sgst="90.00",
            igst="50.00",
            total_tax="230.00",
            supplier_state="Maharashtra",
            customer_state="Maharashtra"
        )
        assert any(f.diagnostic_code == "WARN_UNEXPECTED_IGST_ON_INTRA_STATE" for f in res.findings)

    def test_inter_state_gst_valid(self):
        res = reconcile_gst_tax_split(
            cgst="0.00",
            sgst="0.00",
            igst="180.00",
            total_tax="180.00",
            supplier_state="Maharashtra",
            customer_state="Tamil Nadu"
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 0

    def test_gst_components_sum_does_not_match_total_tax(self):
        res = reconcile_gst_tax_split(
            cgst="90.00",
            sgst="90.00",
            igst="0.00",
            total_tax="200.00"  # Expected 180
        )
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_GST_TAX_COMPONENTS_SUM_MISMATCH" for f in res.findings)


class TestChronologicalDateReconciliation:
    """Tests chronological ordering of invoice date, due date, and processing date."""

    def test_valid_date_sequence(self):
        res = reconcile_chronological_dates(
            invoice_date="2026-01-15",
            due_date="2026-02-15",
            processing_date="2026-01-20"
        )
        assert res.status == ValidationStatus.VALID
        assert len(res.findings) == 0

    def test_due_date_precedes_invoice_date(self):
        res = reconcile_chronological_dates(
            invoice_date="2026-02-01",
            due_date="2026-01-15"
        )
        assert res.status == ValidationStatus.INVALID
        assert any(f.diagnostic_code == "ERR_DUE_DATE_PRECEDES_INVOICE" for f in res.findings)

    def test_future_invoice_date_emits_warning(self):
        future_date = date.today() + timedelta(days=30)
        res = reconcile_chronological_dates(
            invoice_date=future_date.isoformat(),
            processing_date=date.today().isoformat()
        )
        assert any(f.diagnostic_code == "WARN_FUTURE_DOCUMENT_DATE" for f in res.findings)
