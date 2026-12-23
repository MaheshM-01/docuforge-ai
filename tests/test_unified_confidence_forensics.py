"""
DOCUFORGE AI — UNIFIED CONFIDENCE ENGINE FORENSIC REGRESSION SUITE
==================================================================
Verifies the 12 forensic requirements:
1. Dynamic Bayesian posterior (no hardcoded 0.15 scalar).
2. Missing proof gives C_proof = 0.0 and triggers [MISSING_STATUTORY_PROOF].
3. Checksum failure (D5 != 0) activates non-linear invariant veto.
4. Clean genuine documents achieve >= 80% and AUTO_APPROVED.
5. Blurry proof attachment scales dynamically with optical OCR confidence.
6. Unknown document type / OOD handling.
7. High sync with low extraction confidence blocks approval.
8. Low sync with high extraction confidence blocks approval.
9. Missing critical fields blocks approval.
10. Exact boundary testing around 80.0% threshold.
11. Different statutory proof types (Aadhaar, Voter, DL, Passport).
12. Contractual pointer governance without proof attachment.
"""

import pytest
from dataclasses import dataclass
from typing import List, Optional

from nlp.high_dimension_architecture import HighDimensionArchitectureEngine, StatutoryChecksumCalibrator
from validation.unified_compliance_engine import UnifiedComplianceEngine, UnifiedConfidenceWeights
from validation.telecom_reconciliation import reconcile_form_and_proof


@dataclass
class MockOCRLine:
    text: str
    confidence: float


# 1. Dynamic Bayesian posterior (No 0.15 hardcoded scalar)
def test_no_hardcoded_015_scalar_when_proof_missing():
    hda = HighDimensionArchitectureEngine()
    res = hda.compute_high_dimension_detail_metrics(
        customer_name_form="RAMESH KUMAR",
        customer_name_proof=None,
        relative_name_form="SURESH KUMAR",
        relative_name_proof=None,
        mobile_number="9876543210",
        proof_category="identity_attachment",
        proof_id_number=None,
        is_verhoeff_valid=None,
        full_address="House 12-3, Hyderabad",
        pincode="500001",
        p0_raw_lines=[MockOCRLine("RAMESH KUMAR", 0.95), MockOCRLine("9876543210", 0.98)],
        p1_raw_lines=[],
        is_attached_proof_present=False,
    )
    proof_conf = res["high_dimension_architecture"]["field_confidence_breakdown"]["proof_id"]
    assert proof_conf == 0.0, f"Expected 0.0 for missing proof, got {proof_conf}"
    assert proof_conf != 0.15, "0.15 hardcoded scalar must not be used"
    assert any("[PROOF_ATTACHMENT_ABSENT]" in r for r in res["manual_review_reasons"])


# 2. Missing proof documents receive C_proof = 0.0 and route to MANUAL_REVIEW
def test_missing_proof_routes_to_manual_review():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.90,
        proof_statutory_conf=0.0,
        cross_doc_sync_score=0.78,
        is_verhoeff_valid=None,
        has_critical_discrepancy=False,
        is_attached_proof_present=False,
    )
    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False
    assert decision.invariant_details["statutory_proof_presence"] is False
    assert any("[MISSING_STATUTORY_PROOF]" in r for r in decision.manual_review_reasons)


# 3. Checksum failure (D5 != 0) activates non-linear invariant veto
def test_verhoeff_checksum_failure_veto():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    # High scores on extraction and sync, but corrupt Aadhaar checksum
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.98,
        proof_statutory_conf=0.0,
        cross_doc_sync_score=0.98,
        is_verhoeff_valid=False,
        has_critical_discrepancy=False,
        is_attached_proof_present=True,
    )
    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False
    assert decision.invariant_details["verhoeff_checksum"] is False
    assert any("[STATUTORY_VALIDATION_FAILURE]" in r for r in decision.manual_review_reasons)


# 4. Clean genuine documents achieve >= 80% and AUTO_APPROVED
def test_clean_genuine_document_achieves_auto_approval():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.96,
        proof_statutory_conf=0.999,
        cross_doc_sync_score=0.96,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        mean_ocr_confidence=0.88,
        total_ocr_lines=140,
        is_trai_mobile_valid=True,
        is_attached_proof_present=True,
    )
    assert decision.decision == "AUTO_APPROVED"
    assert decision.unified_confidence_percent >= 80.0
    assert decision.all_invariants_satisfied is True
    assert len(decision.manual_review_reasons) == 0


# 5. Blurry proof attachment scales dynamically with optical OCR confidence
def test_blurry_proof_dynamic_scaling():
    hda = HighDimensionArchitectureEngine()
    res = hda.compute_high_dimension_detail_metrics(
        customer_name_form="RAMESH KUMAR",
        customer_name_proof="RAMESH",
        relative_name_form=None,
        relative_name_proof=None,
        mobile_number="9876543210",
        proof_category="aadhaar_card",
        proof_id_number=None,  # Blurry ID could not be extracted
        is_verhoeff_valid=None,
        full_address=None,
        pincode=None,
        p0_raw_lines=[MockOCRLine("RAMESH KUMAR", 0.90)],
        p1_raw_lines=[MockOCRLine("Government of India", 0.70), MockOCRLine("RAMESH", 0.60)],
        is_attached_proof_present=True,
    )
    proof_conf = res["high_dimension_architecture"]["field_confidence_breakdown"]["proof_id"]
    # Mean of p1 lines is (0.70 + 0.60)/2 = 0.65 -> scaled by 0.5 = 0.325
    assert 0.20 <= proof_conf <= 0.40
    assert proof_conf != 0.15, "Must dynamically scale from optical lines"


# 6. Unknown document type / OOD handling
def test_unknown_document_type_statutory_confidence():
    cal = StatutoryChecksumCalibrator()
    is_valid, conf = cal.calibrate_proof_identity("unknown_document", None, None)
    assert is_valid is False
    assert conf == 0.0


# 7. High sync with low extraction confidence blocks approval
def test_high_sync_with_low_extraction_conf_blocks_approval():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.45,  # Severely low extraction quality
        proof_statutory_conf=0.95,
        cross_doc_sync_score=0.98,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        is_attached_proof_present=True,
    )
    # Raw = 0.35 * 0.45 + 0.30 * 0.95 + 0.35 * 0.98 = 0.1575 + 0.285 + 0.343 = 0.7855 (78.55%)
    assert decision.decision == "MANUAL_REVIEW"
    assert decision.unified_confidence_percent < 80.0


# 8. Low sync with high extraction confidence blocks approval
def test_low_sync_with_high_extraction_conf_blocks_approval():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.98,
        proof_statutory_conf=0.98,
        cross_doc_sync_score=0.40,  # Mismatched identity
        is_verhoeff_valid=True,
        has_critical_discrepancy=True,
        discrepancy_reasons=["Name mismatch"],
        is_attached_proof_present=True,
    )
    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False


# 9. Missing critical fields blocks approval
def test_missing_mobile_violates_trai():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = uce.evaluate_compliance(
        detail_extraction_conf=0.90,
        proof_statutory_conf=0.95,
        cross_doc_sync_score=0.95,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        is_trai_mobile_valid=False,  # Missing / invalid mobile
        is_attached_proof_present=True,
    )
    assert decision.decision == "MANUAL_REVIEW"
    assert decision.invariant_details["trai_mobile_compliance"] is False


# 10. Boundary values around 80.0%
def test_threshold_boundary_79_vs_80():
    uce = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    
    # Exactly below 80%
    dec_below = uce.evaluate_compliance(
        detail_extraction_conf=0.79,
        proof_statutory_conf=0.79,
        cross_doc_sync_score=0.79,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        is_attached_proof_present=True,
    )
    assert dec_below.decision == "MANUAL_REVIEW"
    assert dec_below.unified_confidence_percent == 79.0

    # Exactly above 80%
    dec_above = uce.evaluate_compliance(
        detail_extraction_conf=0.81,
        proof_statutory_conf=0.81,
        cross_doc_sync_score=0.81,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        is_attached_proof_present=True,
    )
    assert dec_above.decision == "AUTO_APPROVED"
    assert dec_above.unified_confidence_percent == 81.0


# 11. Different statutory proof types
def test_different_statutory_proof_types():
    cal = StatutoryChecksumCalibrator()
    
    # Aadhaar
    ok_adh, conf_adh = cal.calibrate_proof_identity("aadhaar_card", "234567890123", is_verhoeff_valid=True)
    assert ok_adh is True and conf_adh == 0.999

    # Voter EPIC
    ok_epic, conf_epic = cal.calibrate_proof_identity("voter_id_epic", "XYZ1234567")
    assert ok_epic is True and conf_epic == 0.99

    # Driving Licence
    ok_dl, conf_dl = cal.calibrate_proof_identity("driving_licence", "DL1420110012345")
    assert ok_dl is True and conf_dl == 0.98

    # Passport
    ok_pass, conf_pass = cal.calibrate_proof_identity("passport_government_of_india", "A1234567")
    assert ok_pass is True and conf_pass >= 0.95


# 12. Contractual pointer governance without proof attachment
def test_pointer_governance_unresolved():
    res = reconcile_form_and_proof(
        form_data={"customer_name": "As given in POI attached"},
        proof_data={},
        text0="As given in POI attached",
        text1=""
    )
    score = res["field_reconciliations"]["customer_name"]["similarity_score"]
    notes = res["field_reconciliations"]["customer_name"]["notes"]
    # Form has pointer, proof document is empty -> INSUFFICIENT_EVIDENCE with score 0.50
    assert score == 0.50
    assert "Unresolved contractual pointer" in notes
