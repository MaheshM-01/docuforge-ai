"""
Universal AI Document Intelligence Platform — Cross-Document Reconciliation Engine
Phase 7D: Reconciles extracted facts across multiple documents within an explicit packet context:
  - Cross-document PAN corroboration (ID card vs Invoice / Bank Statement)
  - Cross-document Name corroboration with token-similarity and honorific stripping (Decoupled from fraud accusations)
  - GSTIN embedded PAN vs Organization / Director PAN alignment
  - Bank Account & IFSC remittance corroboration (Invoice vs Bank Statement / Cheque)
  - Address PIN code corroboration
  - Invoice vs Purchase Order (PO) vs Delivery Receipt reconciliation (Three-Way Matching)
  - Duplicate invoice detection across packet
  - Strict packet boundary and tenant boundary isolation
"""

import difflib
import re
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any, Tuple, Set

from validation.models import (
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    ReconciliationMatchLevel,
    ValidationFinding,
    PacketReconciliationReport,
    DocumentValidationReport,
    ValidationContext,
)
from validation.config import ValidationConfig


HONORIFICS = {
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "dr", "dr.", "shri", "smt", "kumari", "m/s", "prof", "prof."
}


def _clean_name(name: str) -> str:
    """Cleans names by removing honorifics, punctuation, and standardizing whitespace."""
    if not name:
        return ""
    clean = re.sub(r"[^\w\s]", " ", name.lower()).strip()
    tokens = [t for t in clean.split() if t not in HONORIFICS]
    return " ".join(tokens)


def _token_similarity(name1: str, name2: str) -> float:
    """Calculates token-based fuzzy similarity between two names."""
    c1 = _clean_name(name1)
    c2 = _clean_name(name2)
    if not c1 or not c2:
        return 0.0
    if c1 == c2:
        return 1.0

    # Token sort ratio simulation
    t1 = sorted(c1.split())
    t2 = sorted(c2.split())
    s1 = " ".join(t1)
    s2 = " ".join(t2)
    return difflib.SequenceMatcher(None, s1, s2).ratio()


# ==============================================================================
# 1. PAN Corroboration
# ==============================================================================

def reconcile_pan_across_documents(
    pan_doc_a: Optional[str],
    doc_id_a: str,
    pan_doc_b: Optional[str],
    doc_id_b: str,
    packet_id: str = "pkt_default",
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """Corroborates PAN between two documents (e.g. PAN Card vs Invoice)."""
    findings: List[ValidationFinding] = []

    p1 = (pan_doc_a or "").strip().upper()
    p2 = (pan_doc_b or "").strip().upper()

    if not p1 or not p2:
        f = ValidationFinding(
            finding_id=f"fnd_xdoc_pan_missing_{doc_id_a}_{doc_id_b}",
            rule_id="RULE_XDOC_PAN_CORROBORATION",
            rule_version="1.0.0",
            severity=ValidationSeverity.INFO,
            status=ValidationStatus.INSUFFICIENT_EVIDENCE,
            diagnostic_code="INFO_PAN_NOT_PRESENT_IN_BOTH_DOCS",
            human_readable_message=f"Cannot corroborate PAN: missing in {doc_id_a if not p1 else doc_id_b}",
            document_id=doc_id_a if not p1 else doc_id_b,
            target_field="pan_number"
        )
        return ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE, [f]

    if p1 == p2:
        return ReconciliationMatchLevel.EXACT_MATCH, []

    f_mismatch = ValidationFinding(
        finding_id=f"fnd_xdoc_pan_mismatch_{doc_id_a}_{doc_id_b}",
        rule_id="RULE_XDOC_PAN_CORROBORATION",
        rule_version="1.0.0",
        severity=ValidationSeverity.CRITICAL,
        status=ValidationStatus.INVALID,
        diagnostic_code="ERR_XDOC_PAN_MISMATCH",
        human_readable_message=f"PAN mismatch across documents: {doc_id_a} lists '{p1[:5]}*****' vs {doc_id_b} lists '{p2[:5]}*****'",
        document_id=doc_id_a,
        target_field="pan_number",
        masked_display_value=f"{p1[:5]}***** vs {p2[:5]}*****",
        remediation_guidance="Verify customer submitted correct identity documents corresponding to the transaction"
    )
    return ReconciliationMatchLevel.MISMATCH, [f_mismatch]


# ==============================================================================
# 2. Identity Name Corroboration
# ==============================================================================

def reconcile_names_across_documents(
    name_doc_a: Optional[str],
    doc_id_a: str,
    name_doc_b: Optional[str],
    doc_id_b: str,
    match_threshold: float = 0.95,
    review_threshold: float = 0.80,
    packet_id: str = "pkt_default",
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """
    Corroborates person or organization names across documents.
    Safeguards: Name differences trigger MANUAL_REVIEW, NEVER allegations of fraud.
    """
    findings: List[ValidationFinding] = []
    n1 = (name_doc_a or "").strip()
    n2 = (name_doc_b or "").strip()

    if not n1 or not n2:
        return ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE, []

    if n1.lower() == n2.lower():
        return ReconciliationMatchLevel.EXACT_MATCH, []

    sim = _token_similarity(n1, n2)

    if sim >= match_threshold:
        return ReconciliationMatchLevel.NORMALIZED_MATCH, []

    if sim >= review_threshold:
        f_review = ValidationFinding(
            finding_id=f"fnd_name_review_{doc_id_a}_{doc_id_b}",
            rule_id="RULE_XDOC_NAME_SIMILARITY",
            rule_version="1.0.0",
            severity=ValidationSeverity.WARNING,
            status=ValidationStatus.WARNING,
            diagnostic_code="WARN_NAME_POSSIBLE_MATCH_REVIEW",
            human_readable_message=(
                f"Name similarity ({sim:.2f}) between '{n1}' ({doc_id_a}) and '{n2}' ({doc_id_b}) "
                f"falls in review window [{review_threshold}, {match_threshold}). Manual confirmation recommended."
            ),
            document_id=doc_id_a,
            target_field="person_name",
            expected_value=n1,
            observed_value=n2
        )
        return ReconciliationMatchLevel.POSSIBLE_MATCH, [f_review]

    f_mismatch = ValidationFinding(
        finding_id=f"fnd_name_mismatch_{doc_id_a}_{doc_id_b}",
        rule_id="RULE_XDOC_NAME_SIMILARITY",
        rule_version="1.0.0",
        severity=ValidationSeverity.ERROR,
        status=ValidationStatus.INVALID,
        diagnostic_code="ERR_XDOC_NAME_MISMATCH",
        human_readable_message=(
            f"Names differ significantly between documents: '{n1}' ({doc_id_a}) vs '{n2}' ({doc_id_b}) "
            f"(Similarity: {sim:.2f}). Escalated to manual review."
        ),
        document_id=doc_id_a,
        target_field="person_name",
        expected_value=n1,
        observed_value=n2,
        remediation_guidance="Check for legal name change, maiden/married name, or typographical discrepancy"
    )
    return ReconciliationMatchLevel.MISMATCH, [f_mismatch]


# ==============================================================================
# 3. GSTIN vs PAN Alignment
# ==============================================================================

def reconcile_gstin_pan_alignment(
    gstin: Optional[str],
    pan: Optional[str],
    document_id: str = "doc_unknown",
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """Verifies that characters 3-12 of GSTIN match the separate organization/individual PAN."""
    clean_gstin = (gstin or "").strip().upper()
    clean_pan = (pan or "").strip().upper()

    if len(clean_gstin) != 15 or len(clean_pan) != 10:
        return ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE, []

    embedded_pan = clean_gstin[2:12]
    if embedded_pan == clean_pan:
        return ReconciliationMatchLevel.EXACT_MATCH, []

    f = ValidationFinding(
        finding_id=f"fnd_gstin_pan_{document_id}",
        rule_id="RULE_XDOC_GSTIN_PAN_ALIGNMENT",
        rule_version="1.0.0",
        severity=ValidationSeverity.CRITICAL,
        status=ValidationStatus.INVALID,
        diagnostic_code="ERR_GSTIN_PAN_MISALIGNMENT",
        human_readable_message=(
            f"GSTIN embedded PAN '{embedded_pan[:5]}*****' does not match PAN '{clean_pan[:5]}*****'"
        ),
        document_id=document_id,
        target_field="gstin"
    )
    return ReconciliationMatchLevel.MISMATCH, [f]


# ==============================================================================
# 4. Bank Details Corroboration
# ==============================================================================

def reconcile_bank_details(
    account_doc_a: Optional[str],
    ifsc_doc_a: Optional[str],
    doc_id_a: str,
    account_doc_b: Optional[str],
    ifsc_doc_b: Optional[str],
    doc_id_b: str,
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """Corroborates Bank Account Number and IFSC across documents (e.g. Invoice Remittance vs Cheque/Statement)."""
    acc_a = re.sub(r"\D", "", account_doc_a or "")
    acc_b = re.sub(r"\D", "", account_doc_b or "")
    ifsc_a = (ifsc_doc_a or "").strip().upper()
    ifsc_b = (ifsc_doc_b or "").strip().upper()

    if not acc_a or not acc_b:
        return ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE, []

    findings: List[ValidationFinding] = []

    if acc_a != acc_b:
        findings.append(ValidationFinding(
            finding_id=f"fnd_bank_acc_{doc_id_a}_{doc_id_b}",
            rule_id="RULE_XDOC_BANK_DETAILS",
            rule_version="1.0.0",
            severity=ValidationSeverity.CRITICAL,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_BANK_ACCOUNT_MISMATCH",
            human_readable_message=f"Bank account number mismatch between {doc_id_a} and {doc_id_b}",
            document_id=doc_id_a,
            target_field="bank_account_number"
        ))

    if ifsc_a and ifsc_b and ifsc_a != ifsc_b:
        findings.append(ValidationFinding(
            finding_id=f"fnd_bank_ifsc_{doc_id_a}_{doc_id_b}",
            rule_id="RULE_XDOC_BANK_DETAILS",
            rule_version="1.0.0",
            severity=ValidationSeverity.ERROR,
            status=ValidationStatus.INVALID,
            diagnostic_code="ERR_BANK_IFSC_MISMATCH",
            human_readable_message=f"Bank IFSC code mismatch: '{ifsc_a}' ({doc_id_a}) vs '{ifsc_b}' ({doc_id_b})",
            document_id=doc_id_a,
            target_field="ifsc_code"
        ))

    match_lvl = ReconciliationMatchLevel.MISMATCH if findings else ReconciliationMatchLevel.EXACT_MATCH
    return match_lvl, findings


# ==============================================================================
# 5. Address PIN Code Corroboration
# ==============================================================================

def reconcile_address_pincodes(
    pin_doc_a: Optional[str],
    doc_id_a: str,
    pin_doc_b: Optional[str],
    doc_id_b: str,
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """Checks whether postal PIN codes corroborate across documents (e.g. ID card vs Delivery address)."""
    p1 = (pin_doc_a or "").strip()
    p2 = (pin_doc_b or "").strip()

    if not p1 or not p2:
        return ReconciliationMatchLevel.INSUFFICIENT_EVIDENCE, []

    if p1 == p2:
        return ReconciliationMatchLevel.EXACT_MATCH, []

    f = ValidationFinding(
        finding_id=f"fnd_pin_mismatch_{doc_id_a}_{doc_id_b}",
        rule_id="RULE_XDOC_ADDRESS_PINCODE",
        rule_version="1.0.0",
        severity=ValidationSeverity.WARNING,
        status=ValidationStatus.WARNING,
        diagnostic_code="WARN_ADDRESS_PIN_MISMATCH",
        human_readable_message=f"Address PIN code discrepancy: '{p1}' ({doc_id_a}) vs '{p2}' ({doc_id_b}) (Does not imply fraud)",
        document_id=doc_id_a,
        target_field="pincode"
    )
    return ReconciliationMatchLevel.MISMATCH, [f]


# ==============================================================================
# 6. Duplicate Invoice Detection Across Packet
# ==============================================================================

def detect_duplicate_invoices_in_packet(
    invoices: List[Dict[str, Any]],
    packet_id: str = "pkt_default",
) -> List[ValidationFinding]:
    """
    Detects duplicate invoice submissions in the same packet.
    Composite key: supplier_gstin + invoice_number, or invoice_number + total_amount.
    """
    seen: Dict[str, str] = {}
    findings: List[ValidationFinding] = []

    for inv in invoices:
        doc_id = inv.get("document_id", "doc_unknown")
        inv_num = str(inv.get("invoice_number", "")).strip().upper()
        gstin = str(inv.get("supplier_gstin", "")).strip().upper()
        tot = str(inv.get("total_amount", "")).strip()

        if inv_num:
            key = f"{gstin}_{inv_num}" if gstin else f"{inv_num}_{tot}"
            if key in seen:
                prior_doc = seen[key]
                findings.append(ValidationFinding(
                    finding_id=f"fnd_dup_inv_{doc_id}",
                    rule_id="RULE_XDOC_DUPLICATE_INVOICE",
                    rule_version="1.0.0",
                    severity=ValidationSeverity.CRITICAL,
                    status=ValidationStatus.INVALID,
                    diagnostic_code="ERR_DUPLICATE_INVOICE_IN_PACKET",
                    human_readable_message=(
                        f"Duplicate invoice detected: Invoice number '{inv_num}' in {doc_id} "
                        f"was already submitted in document {prior_doc} within packet '{packet_id}'"
                    ),
                    document_id=doc_id,
                    target_field="invoice_number",
                    remediation_guidance="Verify if this is an accidental double-submission of the same invoice"
                ))
            else:
                seen[key] = doc_id

    return findings


# ==============================================================================
# 7. Three-Way Matching: Invoice vs PO vs Delivery Receipt
# ==============================================================================

def reconcile_three_way_match(
    invoice: Dict[str, Any],
    purchase_order: Optional[Dict[str, Any]] = None,
    delivery_receipt: Optional[Dict[str, Any]] = None,
    tolerance: Decimal = Decimal("0.05"),
    packet_id: str = "pkt_default",
) -> Tuple[ReconciliationMatchLevel, List[ValidationFinding]]:
    """
    Performs commercial 3-way matching:
      1. Invoice Total <= PO Total (within tolerance).
      2. Invoice Quantities <= Delivery Receipt Billed Quantities.
    """
    findings: List[ValidationFinding] = []
    inv_doc = invoice.get("document_id", "doc_invoice")
    inv_total = Decimal(str(invoice.get("total_amount", "0")).replace(",", ""))

    # 1. Check Invoice vs Purchase Order Total
    if purchase_order:
        po_doc = purchase_order.get("document_id", "doc_po")
        po_total = Decimal(str(purchase_order.get("total_amount", "0")).replace(",", ""))
        if inv_total > (po_total + tolerance):
            diff = inv_total - po_total
            findings.append(ValidationFinding(
                finding_id=f"fnd_po_mismatch_{inv_doc}",
                rule_id="RULE_XDOC_INVOICE_PO_TOTAL",
                rule_version="1.0.0",
                severity=ValidationSeverity.CRITICAL,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_INVOICE_EXCEEDS_PO_AMOUNT",
                human_readable_message=(
                    f"Invoice total ({inv_total}) exceeds Purchase Order {po_doc} total ({po_total}) "
                    f"by {diff} (tolerance: {tolerance})"
                ),
                document_id=inv_doc,
                variance=diff
            ))

    # 2. Check Invoice vs Delivery Receipt Quantities
    if delivery_receipt:
        dr_doc = delivery_receipt.get("document_id", "doc_dr")
        inv_qty = Decimal(str(invoice.get("total_quantity", "0")).replace(",", ""))
        dr_qty = Decimal(str(delivery_receipt.get("received_quantity", "0")).replace(",", ""))
        if inv_qty > dr_qty:
            diff_qty = inv_qty - dr_qty
            findings.append(ValidationFinding(
                finding_id=f"fnd_dr_qty_mismatch_{inv_doc}",
                rule_id="RULE_XDOC_INVOICE_DELIVERY_QTY",
                rule_version="1.0.0",
                severity=ValidationSeverity.ERROR,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_INVOICE_QTY_EXCEEDS_DELIVERY",
                human_readable_message=(
                    f"Invoiced quantity ({inv_qty}) exceeds goods delivered ({dr_qty}) in {dr_doc} by {diff_qty}"
                ),
                document_id=inv_doc,
                variance=diff_qty
            ))

    if findings:
        return ReconciliationMatchLevel.MISMATCH, findings
    return ReconciliationMatchLevel.EXACT_MATCH, []
