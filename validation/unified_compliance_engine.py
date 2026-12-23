"""
Universal AI Document Intelligence Platform — Unified Compliance Engine
========================================================================
Production-grade Mathematical Fusion of:
  1. High-Dimension Detail Extraction Confidence (C_extract)
  2. Statutory Proof Integrity & Algebraic Checksum Confidence (C_proof)
  3. Cross-Document Identity Reconciliation Synchronization Score (S_sync)

Implements the Enterprise 80% Auto-Approval Rule with Non-Linear Safety Invariants:
  - S_unified = (α * C_extract + β * C_proof + γ * S_sync) * Π I(Invariant_m)
  - Auto-Approval iff S_unified >= 0.80 (80.0%) AND all invariants hold.
  - Sub-80% or any invariant violation strictly routes to MANUAL_REVIEW.
"""

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import re
import numpy as np


@dataclass
class UnifiedConfidenceWeights:
    """Evidential weights for unified enterprise confidence calculation."""
    detail_extraction_weight: float = 0.35  # α: 35% detail precision
    proof_statutory_weight: float = 0.30    # β: 30% statutory proof integrity
    cross_doc_sync_weight: float = 0.35     # γ: 35% cross-document reconciliation

    def __post_init__(self):
        total = self.detail_extraction_weight + self.proof_statutory_weight + self.cross_doc_sync_weight
        if not np.isclose(total, 1.0, atol=1e-4):
            raise ValueError(f"Confidence weights must sum to 1.0, got {total}")


@dataclass
class UnifiedComplianceDecision:
    """Structured, explainable compliance outcome."""
    decision: str  # "AUTO_APPROVED" or "MANUAL_REVIEW"
    unified_confidence_score: float  # [0.0, 1.0]
    unified_confidence_percent: float  # [0.0, 100.0]
    is_above_80_threshold: bool
    threshold_percent: float = 80.0

    # Component metrics
    detail_extraction_confidence: float = 0.0
    proof_statutory_confidence: float = 0.0
    cross_doc_sync_score: float = 0.0

    # Safety Invariant Flags
    all_invariants_satisfied: bool = True
    invariant_details: Dict[str, bool] = field(default_factory=dict)

    # Diagnostic & Audit reasons
    manual_review_reasons: List[str] = field(default_factory=list)
    audit_telemetry: Dict[str, Any] = field(default_factory=dict)


class UnifiedComplianceEngine:
    """
    Unified Decision Engine synthesizing Multi-Modal OCR Detail Confidence,
    Statutory Identity Checksum Verification, and NLP Cross-Document Alignment.
    """

    def __init__(
        self,
        weights: Optional[UnifiedConfidenceWeights] = None,
        auto_approval_threshold: float = 0.80,
    ):
        self.weights = weights or UnifiedConfidenceWeights()
        self.threshold = auto_approval_threshold

    def evaluate_compliance(
        self,
        detail_extraction_conf: float,
        proof_statutory_conf: float,
        cross_doc_sync_score: float,
        is_verhoeff_valid: Optional[bool] = None,
        has_critical_discrepancy: bool = False,
        discrepancy_reasons: Optional[List[str]] = None,
        mean_ocr_confidence: float = 1.0,
        total_ocr_lines: int = 20,
        is_trai_mobile_valid: bool = True,
        is_attached_proof_present: bool = True,
    ) -> UnifiedComplianceDecision:
        """
        Executes unified mathematical confidence fusion and enterprise routing.

        Mathematical Model:
            S_raw = α * C_extract + β * C_proof + γ * S_sync
            Π_invariants = I_verhoeff * I_discrepancy * I_optical * I_trai * I_proof
            S_unified = S_raw * Π_invariants

            Decision = AUTO_APPROVED iff S_unified >= 0.80 and Π_invariants == 1
        """
        reasons: List[str] = []
        invariants: Dict[str, bool] = {}

        # 1. Invariant: Mathematical Verhoeff Checksum
        # D5 Dihedral group algorithm: 1 if passed or not applicable, 0 if corrupt
        if is_verhoeff_valid is False:
            invariants["verhoeff_checksum"] = False
            reasons.append("[STATUTORY_VALIDATION_FAILURE] 12-digit Aadhaar number failed mathematical Verhoeff checksum.")
        else:
            invariants["verhoeff_checksum"] = True

        # 2. Invariant: Critical Field Contradiction
        if has_critical_discrepancy:
            invariants["identity_consistency"] = False
            if discrepancy_reasons:
                for r in discrepancy_reasons:
                    reasons.append(f"[CROSS_DOC_DISCREPANCY] {r}")
            else:
                reasons.append("[CROSS_DOC_DISCREPANCY] Critical field mismatch between Form and attached Proof.")
        else:
            invariants["identity_consistency"] = True

        # 3. Invariant: Physical Proof Document Presence
        if not is_attached_proof_present:
            invariants["statutory_proof_presence"] = False
            reasons.append("[MISSING_STATUTORY_PROOF] Physical identity proof document is missing from application.")
        else:
            invariants["statutory_proof_presence"] = True

        # 4. Invariant: Optical Quality / Blurriness Guardrail
        if mean_ocr_confidence < 0.60 or total_ocr_lines < 6:
            invariants["optical_quality"] = False
            reasons.append(
                f"[DEGRADED_SCAN_BLURRY] OCR confidence ({mean_ocr_confidence:.1%}) or line count ({total_ocr_lines}) indicates unreadable/blurry scan."
            )
        else:
            invariants["optical_quality"] = True

        # 5. Invariant: TRAI National Numbering Plan
        if not is_trai_mobile_valid:
            invariants["trai_mobile_compliance"] = False
            reasons.append("[INVALID_TRAI_MOBILE] Mobile number violates TRAI NNP allocation schema.")
        else:
            invariants["trai_mobile_compliance"] = True

        # Composite Invariant Gating Factor Π_invariants
        all_invariants_pass = all(invariants.values())

        # Normalize inputs into [0.0, 1.0]
        c_ext = float(min(max(detail_extraction_conf, 0.0), 1.0))
        c_prf = float(min(max(proof_statutory_conf, 0.0), 1.0))
        s_syn = float(min(max(cross_doc_sync_score, 0.0), 1.0))

        # Convex Linear Evidential Combination
        w_d = self.weights.detail_extraction_weight
        w_p = self.weights.proof_statutory_weight
        w_s = self.weights.cross_doc_sync_weight

        s_raw = (w_d * c_ext) + (w_p * c_prf) + (w_s * s_syn)
        s_raw = round(min(max(s_raw, 0.0), 1.0), 4)

        # Apply Hard-Stop Gating
        if all_invariants_pass:
            s_unified = s_raw
        else:
            # If a statutory invariant is violated (e.g. fake Aadhaar or missing proof),
            # the unified score cannot confer auto-approval.
            s_unified = min(s_raw, 0.7499)

        unified_percent = round(s_unified * 100.0, 2)
        is_above_threshold = (s_unified >= self.threshold) and all_invariants_pass

        # Decision Routing
        if is_above_threshold:
            decision = "AUTO_APPROVED"
        else:
            decision = "MANUAL_REVIEW"
            if s_unified < self.threshold:
                reasons.append(
                    f"[UNIFIED_CONFIDENCE_BELOW_80] Unified enterprise confidence ({unified_percent}%) is below 80.0% threshold."
                )

        audit_telemetry = {
            "formula": "S_unified = (0.35 * C_extract + 0.30 * C_proof + 0.35 * S_sync) * Gating",
            "weights": {
                "detail_extraction": w_d,
                "proof_statutory": w_p,
                "cross_doc_sync": w_s,
            },
            "component_scores": {
                "detail_extraction_confidence": c_ext,
                "proof_statutory_confidence": c_prf,
                "cross_doc_sync_score": s_syn,
            },
            "raw_weighted_score": s_raw,
            "invariant_gating_applied": not all_invariants_pass,
            "invariants_passed": invariants,
        }

        return UnifiedComplianceDecision(
            decision=decision,
            unified_confidence_score=s_unified,
            unified_confidence_percent=unified_percent,
            is_above_80_threshold=is_above_threshold,
            threshold_percent=self.threshold * 100.0,
            detail_extraction_confidence=c_ext,
            proof_statutory_confidence=c_prf,
            cross_doc_sync_score=s_syn,
            all_invariants_satisfied=all_invariants_pass,
            invariant_details=invariants,
            manual_review_reasons=reasons,
            audit_telemetry=audit_telemetry,
        )


def reconcile_post_extraction_compliance(
    doc_type: str,
    extracted_data: Dict[str, Any],
    validation_results: Dict[str, Any],
    missing_fields: List[str],
    illegible_count: int = 0,
    recon_decision: Optional[str] = None,
    recon_reasons: Optional[List[str]] = None,
    name_validation: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Reconciles post-extraction signals (Step 6.4-6.6) with compliance_decision,
    review_required, manual_review_queue, and audit_verification so top-level status
    and compliance metadata never contradict one another.
    """
    blocking_reasons: List[str] = []
    recon_reasons = recon_reasons or []

    audit = validation_results.get("audit_verification")
    audit_dict = audit if isinstance(audit, dict) else {}

    queue = validation_results.get("manual_review_queue")
    if not isinstance(queue, dict):
        queue = {
            "requires_human_review": False,
            "escalation_level": "NONE",
            "total_flagged_fields": 0,
            "items_to_review": [],
            "reviewer_instructions": "All thresholds satisfied.",
        }
    items = list(queue.get("items_to_review") or [])
    existing_item_names = {str(it.get("field_name")) for it in items if isinstance(it, dict)}

    def _add_review_item(field_name: str, val: Any, reason: str) -> None:
        if field_name not in existing_item_names:
            items.append({
                "field_name": field_name,
                "extracted_value": val,
                "confidence": 0.0,
                "threshold": float(validation_results.get("threshold_used", 0.85) or 0.85),
                "status": "FLAGGED_MANUAL_REVIEW",
                "bounding_box": None,
                "crop_image_path": None,
                "reason": reason,
                "suggested_correction": None,
            })
            existing_item_names.add(field_name)

    if doc_type == "airtel_caf":
        pin_val = str(extracted_data.get("pin_code") or "").strip()
        if not re.match(r"^[1-8][0-9]{5}$", pin_val):
            blocking_reasons.append("PIN_CODE_UNRESOLVED")
            _add_review_item("pin_code", pin_val or "NOT_EXTRACTED", "Residential/Proof PIN code missing or unresolved.")

        house_val = str(extracted_data.get("house_or_flat") or "").strip()
        if not house_val or house_val.upper() in ("NOT_EXTRACTED", "NOT_DETECTED"):
            blocking_reasons.append("HOUSE_NUMBER_UNRESOLVED")
            _add_review_item("house_or_flat", house_val or "NOT_EXTRACTED", "House/Flat number missing or unresolved.")

        if audit_dict.get("customer_signature_detected") is False:
            blocking_reasons.append("CUSTOMER_SIGNATURE_UNVERIFIED")
            _add_review_item("customer_signature_detected", False, "Customer signature not visually verified.")
        if audit_dict.get("retailer_stamp_detected") is False:
            blocking_reasons.append("RETAILER_STAMP_UNVERIFIED")
            _add_review_item("retailer_stamp_detected", False, "Retailer/POS stamp not visually verified.")
        if audit_dict.get("customer_photo_detected") is False:
            blocking_reasons.append("CUSTOMER_PHOTO_UNVERIFIED")
            _add_review_item("customer_photo_detected", False, "Applicant photograph not visually verified.")

    kyc_customer_doc_types = {
        "airtel_caf", "aadhaar_card", "pan_card", "voter_id", "passport", "driving_license", "kyc_document"
    }

    if isinstance(name_validation, dict):
        n_stat = name_validation.get("validation_status")
        n_errs = name_validation.get("validation_errors") or name_validation.get("manual_review_reasons") or []
        if n_stat == "MISMATCH":
            blocking_reasons.append("CUSTOMER_NAME_MISMATCH")
            _add_review_item(
                "customer_name",
                name_validation.get("original_value"),
                "; ".join(n_errs[:3]) if n_errs else "Material conflict across customer-name evidence.",
            )
        elif n_stat == "NOT_FOUND" and doc_type in kyc_customer_doc_types:
            blocking_reasons.append("CUSTOMER_NAME_NOT_FOUND")
            _add_review_item(
                "customer_name",
                None,
                "; ".join(n_errs[:3]) if n_errs else "Customer name missing from OCR evidence; manual review required.",
            )
        elif n_stat == "NEEDS_REVIEW" and doc_type == "airtel_caf":
            blocking_reasons.append("CUSTOMER_NAME_NEEDS_REVIEW")
            _add_review_item(
                "customer_name",
                name_validation.get("original_value"),
                "; ".join(n_errs[:3]) if n_errs else "Customer name evidence requires human review.",
            )

    if illegible_count > 0:
        blocking_reasons.append(f"ILLEGIBLE_HANDWRITING_{illegible_count}")
        _add_review_item("handwriting_illegible", illegible_count, f"{illegible_count} handwritten region(s) flagged illegible.")

    if recon_decision in ("MANUAL_REVIEW_REQUIRED", "REJECTED"):
        blocking_reasons.append(f"CROSS_PAGE_RECON_{recon_decision}")
        _add_review_item(
            "cross_page_reconciliation",
            recon_decision,
            "; ".join(recon_reasons[:3]) if recon_reasons else f"Cross-page reconciliation returned {recon_decision}.",
        )

    if blocking_reasons:
        new_decision = "REJECTED" if recon_decision == "REJECTED" else "MAP_TO_MANUAL_REVIEW"
        validation_results["compliance_decision"] = new_decision
        validation_results["review_required"] = True
        queue["requires_human_review"] = True
        queue["items_to_review"] = items
        queue["total_flagged_fields"] = len(items)
        queue["escalation_level"] = "HIGH" if (new_decision == "REJECTED" or len(blocking_reasons) >= 2) else "MEDIUM"
        queue["reviewer_instructions"] = f"Manual review required due to: {', '.join(blocking_reasons)}"
        validation_results["manual_review_queue"] = queue

        existing_reasons = list(validation_results.get("manual_review_reasons") or [])
        for br in blocking_reasons:
            if br not in existing_reasons:
                existing_reasons.append(br)
        if existing_reasons:
            validation_results["manual_review_reasons"] = existing_reasons

        if isinstance(audit_dict, dict) and audit_dict:
            flags = list(audit_dict.get("audit_flags") or [])
            for br in blocking_reasons:
                if br not in flags:
                    flags.append(br)
            audit_dict["audit_flags"] = flags
            validation_results["audit_verification"] = audit_dict

    return validation_results, blocking_reasons

