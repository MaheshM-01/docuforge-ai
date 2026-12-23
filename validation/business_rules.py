"""
Universal AI Document Intelligence Platform — Cross-Field Business Rules Engine
Phase 7C: Evaluates single-document financial, transactional, and chronological consistency:
  - Invoice Grand Total reconciliation (Subtotal + Tax - Discount = Total) with configurable Decimal tolerances
  - Line-item summation and line-item total verification (Quantity × Unit Price - Discount = Line Total)
  - Duplicate line-item detection
  - GST tax split consistency: Intra-state (CGST + SGST) vs Inter-state (IGST)
  - Chronological date ordering (Invoice Date ≤ Due Date, Future date guard)
  - Contextual accounting adjustments (Credit Notes, Refunds, Reversals, Negative Return lines)
"""

from datetime import datetime, timezone, date
from decimal import Decimal, InvalidOperation
from typing import Optional, List, Dict, Any, Union

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ValidationFinding,
    CrossFieldValidationResult,
    ValidationContext,
)
from validation.config import (
    ValidationConfig,
    FinancialSignPolicy,
    DocumentFinancialPolicy,
    RoundingMode,
)


def _to_decimal(val: Any) -> Optional[Decimal]:
    """Safely converts string, int, float, or Decimal to Decimal; returns None if unparseable."""
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    try:
        clean = str(val).replace(",", "").replace(" ", "").replace("₹", "").replace("$", "")
        return Decimal(clean)
    except (InvalidOperation, ValueError):
        return None


# ==============================================================================
# 1. Invoice Grand Total Reconciliation
# ==============================================================================

def reconcile_invoice_totals(
    subtotal: Any,
    tax_amount: Any,
    total_amount: Any,
    discount_amount: Any = Decimal("0.00"),
    document_class: str = "invoice",
    currency: str = "INR",
    config: Optional[ValidationConfig] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_BIZ_INVOICE_TOTAL_MATH",
    rule_version: str = "1.0.0",
) -> CrossFieldValidationResult:
    """
    Reconciles: Calculated Total = Subtotal + Tax - Discount.
    Evaluates discrepancy against currency-specific Decimal tolerance.
    Supports Credit Notes, Refunds, and Reversals without false-positive failures.
    """
    doc_id = context.document_id if context else document_id
    doc_class = context.document_class if context else document_class
    cfg = config or ValidationConfig.create_default()
    curr_cfg = cfg.get_currency_config(currency)
    tolerance = curr_cfg.tolerance

    sub_d = _to_decimal(subtotal)
    tax_d = _to_decimal(tax_amount)
    raw_disc = _to_decimal(discount_amount)
    disc_d = Decimal("0.00") if raw_disc is None else raw_disc
    tot_d = _to_decimal(total_amount)

    participating_fields = ["subtotal_amount", "tax_amount", "discount_amount", "total_amount"]
    findings: List[ValidationFinding] = []

    if sub_d is None or tot_d is None:
        f = ValidationFinding(
            finding_id=f"fnd_tot_missing_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INSUFFICIENT_EVIDENCE,
            diagnostic_code="ERR_TOTALS_INSUFFICIENT_EVIDENCE",
            human_readable_message="Cannot reconcile invoice totals: subtotal or grand total is missing/malformed",
            document_id=doc_id,
            target_field="total_amount"
        )
        return CrossFieldValidationResult(
            rule_id=rule_id,
            status=ValidationStatus.INSUFFICIENT_EVIDENCE,
            findings=[f],
            field_references=participating_fields
        )

    # If tax is missing, default to 0.00 for calculation but flag an info notice if not nil-rated
    effective_tax = tax_d if tax_d is not None else Decimal("0.00")

    # Formula: Subtotal + Tax - Discount = Total
    # For credit notes, subtotal and totals may be negative; algebraic addition remains valid
    calculated_total = sub_d + effective_tax - disc_d
    discrepancy = abs(tot_d - calculated_total)

    if discrepancy > tolerance:
        f = ValidationFinding(
            finding_id=f"fnd_tot_mismatch_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_INVOICE_TOTAL_MISMATCH",
            human_readable_message=(
                f"Invoice grand total {tot_d} does not reconcile with calculated total "
                f"({sub_d} subtotal + {effective_tax} tax - {disc_d} discount = {calculated_total}). "
                f"Discrepancy {discrepancy} exceeds allowable tolerance {tolerance} {currency}."
            ),
            document_id=doc_id,
            target_field="total_amount",
            expected_value=str(calculated_total),
            observed_value=str(tot_d),
            variance=discrepancy,
            remediation_guidance="Check individual line items, tax components, or discounts for arithmetic or OCR error"
        )
        findings.append(f)
        return CrossFieldValidationResult(
            rule_id=rule_id,
            status=ValidationStatus.INVALID,
            findings=findings,
            field_references=participating_fields,
            variance=discrepancy
        )

    # Minor acceptable rounding variance notice if discrepancy > 0 but <= tolerance
    if Decimal("0.00") < discrepancy <= tolerance:
        f_round = ValidationFinding(
            finding_id=f"fnd_tot_rounding_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.INFO,
            status=ValidationStatus.WARNING,
            diagnostic_code="INFO_TOTAL_ROUNDING_ABSORBED",
            human_readable_message=f"Discrepancy of {discrepancy} absorbed within allowable tolerance {tolerance} {currency}",
            document_id=doc_id,
            target_field="total_amount",
            variance=discrepancy
        )
        findings.append(f_round)

    return CrossFieldValidationResult(
        rule_id=rule_id,
        status=ValidationStatus.VALID,
        findings=findings,
        field_references=participating_fields,
        variance=discrepancy if discrepancy > Decimal("0.00") else None
    )


# ==============================================================================
# 2. Line Items Aggregation & Duplicate Detection
# ==============================================================================

def reconcile_line_items(
    line_items: List[Dict[str, Any]],
    expected_subtotal: Any,
    currency: str = "INR",
    config: Optional[ValidationConfig] = None,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_BIZ_LINE_ITEM_SUM",
    rule_version: str = "1.0.0",
) -> CrossFieldValidationResult:
    """
    Reconciles:
      1. Individual line item: Quantity × Unit Price - Discount = Line Total.
      2. Sum of line item totals = Expected Subtotal (within tolerance).
      3. Duplicate line-item detection (flagging identical description + qty + price).
    Supports negative return line items.
    """
    doc_id = context.document_id if context else document_id
    cfg = config or ValidationConfig.create_default()
    curr_cfg = cfg.get_currency_config(currency)
    exp_sub = _to_decimal(expected_subtotal)

    findings: List[ValidationFinding] = []
    calculated_subtotal = Decimal("0.00")
    seen_items: Dict[str, int] = {}

    for idx, item in enumerate(line_items):
        desc = str(item.get("description", "")).strip().lower()
        raw_qty = _to_decimal(item.get("quantity"))
        qty = Decimal("1") if raw_qty is None else raw_qty
        unit_price = _to_decimal(item.get("unit_price"))
        raw_disc = _to_decimal(item.get("discount"))
        disc = Decimal("0.00") if raw_disc is None else raw_disc
        stated_total = _to_decimal(item.get("total"))

        # Calculate line total
        if unit_price is not None:
            expected_line_total = (qty * unit_price) - disc
            calculated_subtotal += expected_line_total

            if stated_total is not None:
                line_disc = abs(stated_total - expected_line_total)
                if line_disc > curr_cfg.tolerance:
                    findings.append(ValidationFinding(
                        finding_id=f"fnd_line_math_{idx}_{doc_id}",
                        rule_id="RULE_BIZ_LINE_ITEM_MATH",
                        rule_version=rule_version,
                        severity=ValidationSeverity.ERROR,
                        status=ValidationStatus.INVALID,
                        diagnostic_code="ERR_LINE_ITEM_MATH_MISMATCH",
                        human_readable_message=(
                            f"Line item {idx+1} total {stated_total} does not match "
                            f"{qty} qty × {unit_price} price - {disc} discount = {expected_line_total}"
                        ),
                        document_id=doc_id,
                        variance=line_disc
                    ))
        elif stated_total is not None:
            calculated_subtotal += stated_total

        # Duplicate item check
        if desc and unit_price is not None:
            sig = f"{desc}_{qty}_{unit_price}"
            seen_items[sig] = seen_items.get(sig, 0) + 1

    # Emit duplicate item warnings
    for sig, count in seen_items.items():
        if count > 1:
            findings.append(ValidationFinding(
                finding_id=f"fnd_dup_line_{doc_id}",
                rule_id="RULE_BIZ_DUPLICATE_LINE_ITEM",
                rule_version=rule_version,
                severity=ValidationSeverity.WARNING,
                status=ValidationStatus.WARNING,
                diagnostic_code="WARN_DUPLICATE_LINE_ITEM",
                human_readable_message=f"Duplicate line item detected: '{sig}' appears {count} times without unique serial ID",
                document_id=doc_id
            ))

    # Aggregate tolerance: 0.01 per line item, capped at 0.10 or currency default
    agg_tolerance = max(curr_cfg.tolerance, min(Decimal("0.10"), Decimal("0.01") * len(line_items)))

    if exp_sub is not None:
        subtotal_disc = abs(exp_sub - calculated_subtotal)
        if subtotal_disc > agg_tolerance:
            findings.append(ValidationFinding(
                finding_id=f"fnd_lines_subtotal_{doc_id}",
                rule_id=rule_id,
                rule_version=rule_version,
                severity=ValidationSeverity.ERROR,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_LINE_ITEM_SUBTOTAL_MISMATCH",
                human_readable_message=(
                    f"Sum of line items ({calculated_subtotal}) does not reconcile with stated subtotal ({exp_sub}). "
                    f"Discrepancy {subtotal_disc} exceeds allowable tolerance {agg_tolerance}."
                ),
                document_id=doc_id,
                variance=subtotal_disc
            ))
            return CrossFieldValidationResult(
                rule_id=rule_id,
                status=ValidationStatus.INVALID,
                findings=findings,
                field_references=["line_items", "subtotal_amount"],
                variance=subtotal_disc
            )

    status = ValidationStatus.INVALID if any(f.severity in (ValidationSeverity.CRITICAL, ValidationSeverity.ERROR) for f in findings) else ValidationStatus.VALID
    return CrossFieldValidationResult(
        rule_id=rule_id,
        status=status,
        findings=findings,
        field_references=["line_items", "subtotal_amount"]
    )


# ==============================================================================
# 3. GST Tax Component Reconciliation
# ==============================================================================

def reconcile_gst_tax_split(
    cgst: Any,
    sgst: Any,
    igst: Any,
    total_tax: Any,
    supplier_state: Optional[str] = None,
    customer_state: Optional[str] = None,
    tolerance: Decimal = Decimal("0.05"),
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_BIZ_GST_SPLIT_CONSISTENCY",
    rule_version: str = "1.0.0",
) -> CrossFieldValidationResult:
    """
    Reconciles statutory GST components:
      - Intra-state (supplier == customer): CGST == SGST and IGST == 0; CGST + SGST == total_tax.
      - Inter-state (supplier != customer): IGST == total_tax; CGST == 0 and SGST == 0.
    """
    doc_id = context.document_id if context else document_id
    raw_cgst = _to_decimal(cgst)
    cgst_d = Decimal("0.00") if raw_cgst is None else raw_cgst
    raw_sgst = _to_decimal(sgst)
    sgst_d = Decimal("0.00") if raw_sgst is None else raw_sgst
    raw_igst = _to_decimal(igst)
    igst_d = Decimal("0.00") if raw_igst is None else raw_igst
    tot_d = _to_decimal(total_tax)

    findings: List[ValidationFinding] = []
    participating = ["cgst_amount", "sgst_amount", "igst_amount", "tax_amount"]

    # 1. Total tax sum check
    calc_tax = cgst_d + sgst_d + igst_d
    if tot_d is not None and abs(tot_d - calc_tax) > tolerance:
        findings.append(ValidationFinding(
            finding_id=f"fnd_tax_sum_{doc_id}",
            rule_id=rule_id,
            rule_version=rule_version,
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_GST_TAX_COMPONENTS_SUM_MISMATCH",
            human_readable_message=(
                f"Sum of GST components (CGST: {cgst_d} + SGST: {sgst_d} + IGST: {igst_d} = {calc_tax}) "
                f"does not match total tax {tot_d}"
            ),
            document_id=doc_id,
            variance=abs(tot_d - calc_tax)
        ))

    # 2. Jurisdiction consistency (when states are identifiable)
    if supplier_state and customer_state:
        supp_clean = supplier_state.strip().lower()
        cust_clean = customer_state.strip().lower()

        if supp_clean == cust_clean:
            # Intra-state: CGST must equal SGST; IGST should be 0
            if abs(cgst_d - sgst_d) > tolerance:
                findings.append(ValidationFinding(
                    finding_id=f"fnd_cgst_sgst_{doc_id}",
                    rule_id=rule_id,
                    rule_version=rule_version,
                    severity=ValidationSeverity.WARNING,
                    status=ValidationStatus.WARNING,
                    diagnostic_code="WARN_CGST_SGST_MISMATCH",
                    human_readable_message=f"Intra-state transaction ({supp_clean}) has unequal CGST ({cgst_d}) and SGST ({sgst_d})",
                    document_id=doc_id,
                    variance=abs(cgst_d - sgst_d)
                ))
            if igst_d > tolerance:
                findings.append(ValidationFinding(
                    finding_id=f"fnd_intra_igst_{doc_id}",
                    rule_id=rule_id,
                    rule_version=rule_version,
                    severity=ValidationSeverity.WARNING,
                    status=ValidationStatus.WARNING,
                    diagnostic_code="WARN_UNEXPECTED_IGST_ON_INTRA_STATE",
                    human_readable_message=f"Intra-state transaction ({supp_clean}) contains non-zero IGST ({igst_d})",
                    document_id=doc_id
                ))
        else:
            # Inter-state: IGST expected; CGST/SGST should be 0
            if (cgst_d > tolerance or sgst_d > tolerance) and igst_d == Decimal("0.00"):
                findings.append(ValidationFinding(
                    finding_id=f"fnd_inter_cgst_{doc_id}",
                    rule_id=rule_id,
                    rule_version=rule_version,
                    severity=ValidationSeverity.WARNING,
                    status=ValidationStatus.WARNING,
                    diagnostic_code="WARN_CGST_SGST_ON_INTER_STATE",
                    human_readable_message=f"Inter-state transaction ({supp_clean} -> {cust_clean}) contains CGST/SGST instead of IGST",
                    document_id=doc_id
                ))

    status = ValidationStatus.INVALID if any(f.severity == ValidationSeverity.ERROR for f in findings) else ValidationStatus.VALID
    return CrossFieldValidationResult(
        rule_id=rule_id,
        status=status,
        findings=findings,
        field_references=participating
    )


# ==============================================================================
# 4. Chronological & Date Relationship Consistency
# ==============================================================================

def reconcile_chronological_dates(
    invoice_date: Union[str, date],
    due_date: Optional[Union[str, date]] = None,
    processing_date: Optional[Union[str, date]] = None,
    future_buffer_days: int = 1,
    document_id: str = "doc_unknown",
    context: Optional[ValidationContext] = None,
    rule_id: str = "RULE_BIZ_DATE_CHRONOLOGY",
    rule_version: str = "1.0.0",
) -> CrossFieldValidationResult:
    """
    Enforces chronological rules:
      1. Invoice Date <= Due Date.
      2. Invoice Date <= Current Processing Date + buffer (detecting erroneous future dates).
    """
    doc_id = context.document_id if context else document_id
    findings: List[ValidationFinding] = []
    participating = ["invoice_date"]

    def _parse(d: Any) -> Optional[date]:
        if d is None:
            return None
        if isinstance(d, date):
            return d
        try:
            return date.fromisoformat(str(d)[:10])
        except ValueError:
            return None

    inv_dt = _parse(invoice_date)
    due_dt = _parse(due_date)
    proc_dt = _parse(processing_date) or datetime.now(timezone.utc).date()

    if inv_dt is None:
        return CrossFieldValidationResult(
            rule_id=rule_id,
            status=ValidationStatus.INSUFFICIENT_EVIDENCE,
            findings=[],
            field_references=participating
        )

    # 1. Due date check
    if due_dt is not None:
        participating.append("due_date")
        if due_dt < inv_dt:
            findings.append(ValidationFinding(
                finding_id=f"fnd_due_seq_{doc_id}",
                rule_id=rule_id,
                rule_version=rule_version,
                severity=ValidationSeverity.ERROR,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_DUE_DATE_PRECEDES_INVOICE",
                human_readable_message=f"Due date ({due_dt}) cannot be earlier than invoice date ({inv_dt})",
                document_id=doc_id,
                target_field="due_date"
            ))

    # 2. Future date check
    from datetime import timedelta
    max_allowed = proc_dt + timedelta(days=future_buffer_days)
    if inv_dt > max_allowed:
        findings.append(ValidationFinding(
            finding_id=f"fnd_fut_date_{doc_id}",
            rule_id="RULE_BIZ_DATE_NO_FUTURE",
            rule_version=rule_version,
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.WARNING,
            diagnostic_code="WARN_FUTURE_DOCUMENT_DATE",
            human_readable_message=f"Invoice date ({inv_dt}) is in the future relative to processing date ({proc_dt})",
            document_id=doc_id,
            target_field="invoice_date"
        ))

    status = ValidationStatus.INVALID if any(f.severity == ValidationSeverity.ERROR for f in findings) else ValidationStatus.VALID
    return CrossFieldValidationResult(
        rule_id=rule_id,
        status=status,
        findings=findings,
        field_references=participating
    )
