"""
Tests for Unified Compliance Engine (Formula Fusion & 80% Threshold Routing).
"""

import pytest
from validation.unified_compliance_engine import (
    UnifiedComplianceEngine,
    UnifiedConfidenceWeights,
    UnifiedComplianceDecision,
)


def test_clean_genuine_document_auto_approved():
    """A clean application with high detail extraction, valid proof and high sync must be AUTO_APPROVED."""
    engine = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = engine.evaluate_compliance(
        detail_extraction_conf=0.96,
        proof_statutory_conf=0.999,
        cross_doc_sync_score=0.95,
        is_verhoeff_valid=True,
        has_critical_discrepancy=False,
        mean_ocr_confidence=0.88,
        total_ocr_lines=150,
        is_trai_mobile_valid=True,
        is_attached_proof_present=True,
    )

    # 0.35 * 0.96 + 0.30 * 0.999 + 0.35 * 0.95 = 0.336 + 0.2997 + 0.3325 = 0.9682 (96.82%)
    assert decision.decision == "AUTO_APPROVED"
    assert decision.unified_confidence_percent >= 80.0
    assert decision.is_above_80_threshold is True
    assert decision.all_invariants_satisfied is True
    assert len(decision.manual_review_reasons) == 0


def test_missing_proof_sub_80_manual_review():
    """Missing physical proof yields ~56% unified confidence and must route to MANUAL_REVIEW."""
    engine = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = engine.evaluate_compliance(
        detail_extraction_conf=0.68,
        proof_statutory_conf=0.15,
        cross_doc_sync_score=0.7887,
        is_verhoeff_valid=None,
        has_critical_discrepancy=False,
        mean_ocr_confidence=0.75,
        total_ocr_lines=80,
        is_trai_mobile_valid=True,
        is_attached_proof_present=False,  # Proof missing
    )

    assert decision.decision == "MANUAL_REVIEW"
    assert decision.unified_confidence_percent < 80.0
    assert decision.is_above_80_threshold is False
    assert decision.all_invariants_satisfied is False
    assert any("[MISSING_STATUTORY_PROOF]" in r for r in decision.manual_review_reasons)
    assert any("[UNIFIED_CONFIDENCE_BELOW_80]" in r for r in decision.manual_review_reasons)


def test_verhoeff_checksum_failure_hard_stop():
    """Even if extraction and sync are 99%, an Aadhaar Verhoeff checksum failure must block auto-approval."""
    engine = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = engine.evaluate_compliance(
        detail_extraction_conf=0.98,
        proof_statutory_conf=0.95,
        cross_doc_sync_score=0.98,
        is_verhoeff_valid=False,  # Tampered / checksum corrupt Aadhaar
        has_critical_discrepancy=False,
        mean_ocr_confidence=0.90,
        total_ocr_lines=120,
        is_trai_mobile_valid=True,
        is_attached_proof_present=True,
    )

    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False
    assert decision.invariant_details["verhoeff_checksum"] is False
    assert any("[STATUTORY_VALIDATION_FAILURE]" in r for r in decision.manual_review_reasons)


def test_critical_name_discrepancy_hard_stop():
    """A confirmed identity name mismatch blocks auto-approval even if scores are otherwise high."""
    engine = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = engine.evaluate_compliance(
        detail_extraction_conf=0.88,
        proof_statutory_conf=0.95,
        cross_doc_sync_score=0.65,
        is_verhoeff_valid=True,
        has_critical_discrepancy=True,
        discrepancy_reasons=["Name mismatch: Form 'RAMESH' != Proof 'SURESH'"],
        mean_ocr_confidence=0.85,
        total_ocr_lines=100,
        is_trai_mobile_valid=True,
        is_attached_proof_present=True,
    )

    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False
    assert decision.invariant_details["identity_consistency"] is False
    assert any("Name mismatch: Form 'RAMESH' != Proof 'SURESH'" in r for r in decision.manual_review_reasons)


def test_blurry_scan_optical_guardrail():
    """Degraded or blurry scan with low mean confidence (<0.60) routes to MANUAL_REVIEW."""
    engine = UnifiedComplianceEngine(auto_approval_threshold=0.80)
    decision = engine.evaluate_compliance(
        detail_extraction_conf=0.82,
        proof_statutory_conf=0.85,
        cross_doc_sync_score=0.85,
        is_verhoeff_valid=None,
        has_critical_discrepancy=False,
        mean_ocr_confidence=0.45,  # Severely blurry
        total_ocr_lines=4,         # Insufficient lines
        is_trai_mobile_valid=True,
        is_attached_proof_present=True,
    )

    assert decision.decision == "MANUAL_REVIEW"
    assert decision.all_invariants_satisfied is False
    assert decision.invariant_details["optical_quality"] is False
    assert any("[DEGRADED_SCAN_BLURRY]" in r for r in decision.manual_review_reasons)


def test_weights_normalization_validation():
    """Invalid weights that do not sum to 1.0 must raise ValueError."""
    with pytest.raises(ValueError):
        UnifiedConfidenceWeights(
            detail_extraction_weight=0.5,
            proof_statutory_weight=0.5,
            cross_doc_sync_weight=0.5,  # Sum = 1.5 != 1.0
        )
