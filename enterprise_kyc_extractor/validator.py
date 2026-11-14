"""
DocuForge Enterprise Telecom KYC - Compliance, Cross-Reconciliation & HITL Subsystem
Validates Verhoeff checksums, cross-checks fields, routes low-confidence items to Manual Review.
"""

from typing import Tuple, List, Dict, Any, Optional

from enterprise_kyc_extractor.models import (
    FieldExtraction,
    FieldStatus,
    ManualReviewItem,
    ManualReviewQueue,
    DecisionStatus,
    AuditVerification,
)


from enterprise_kyc_extractor.core.interfaces import IValidator


class TelecomKYCValidator(IValidator):
    # Verhoeff algorithm multiplication table d
    _VERHOEFF_D = (
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
        (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
        (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
        (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
        (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
        (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
        (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
        (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
        (9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
    )

    # Permutation table p
    _VERHOEFF_P = (
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
        (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
        (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
        (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
        (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
        (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
        (7, 0, 4, 6, 9, 1, 3, 2, 5, 8)
    )

    @classmethod
    def validate_aadhaar_verhoeff(cls, aadhaar: str) -> bool:
        """Alias for validate_verhoeff adhering to IValidator interface."""
        return cls.validate_verhoeff(aadhaar)

    @classmethod
    def validate_verhoeff(cls, number_str: str) -> bool:
        """Validates 12-digit Indian Aadhaar number using the Verhoeff checksum algorithm."""
        digits = [int(c) for c in number_str if c.isdigit()]
        if len(digits) != 12:
            return False

        c = 0
        for i, digit in enumerate(reversed(digits)):
            c = cls._VERHOEFF_D[c][cls._VERHOEFF_P[i % 8][digit]]

        return c == 0

    @classmethod
    def validate_sim_iccid(cls, iccid: str) -> Tuple[bool, str]:
        clean = "".join(filter(str.isdigit, iccid))
        if len(clean) not in (19, 20):
            return False, f"Invalid length {len(clean)} (must be 19 or 20 digits)"

        if not clean.startswith("8991"):
            return False, f"Invalid prefix '{clean[:4]}' (must begin with 8991 for India Telecom)"

        return True, "Valid Telecom ICCID"

    @classmethod
    def validate_mobile_number(cls, mobile: str) -> Tuple[bool, str]:
        clean = "".join(filter(str.isdigit, mobile))
        if len(clean) != 10:
            return False, f"Invalid mobile length {len(clean)} (must be 10 digits)"

        if clean[0] not in "6789":
            return False, f"Invalid mobile prefix '{clean[0]}' (must start with 6, 7, 8, or 9)"

        return True, "Valid Mobile Number"

    @classmethod
    def validate_pin_code(cls, pin: str, expected_state: str = "Andhra Pradesh") -> bool:
        """Alias for validate_pin_code_state adhering to IValidator interface."""
        valid, _ = cls.validate_pin_code_state(pin, expected_state)
        return valid

    @classmethod
    def validate_pin_code_state(cls, pin: str, state: str) -> Tuple[bool, str]:
        clean = "".join(filter(str.isdigit, pin))
        if len(clean) != 6:
            return False, f"PIN code must be 6 digits, got {len(clean)}"

        prefix = int(clean[:2])
        if "andhra" in state.lower() or "telangana" in state.lower():
            if prefix in range(50, 54):
                return True, "PIN code matches Andhra Pradesh telecom circle"
            else:
                return False, f"PIN prefix {prefix} does not match Andhra Pradesh (expected 50-53)"

        return True, "PIN code structurally valid"

    @classmethod
    def reconcile_caf_record(
        cls,
        aadhaar_header: str,
        aadhaar_poi: str,
        aadhaar_poa: str,
        allocated_mobile: str,
        sim_iccid: str,
        pin_code: str,
        state: str,
        has_photo: bool,
        has_signature: bool,
        has_retailer_stamp: bool
    ) -> Dict[str, Any]:
        """Cross-checks all form fields and produces forensic audit verification."""
        audit_flags: List[str] = []

        # 1. Cross-match Aadhaar
        c_head = "".join(filter(str.isdigit, aadhaar_header))
        c_poi = "".join(filter(str.isdigit, aadhaar_poi))
        c_poa = "".join(filter(str.isdigit, aadhaar_poa))

        cross_match = (c_head == c_poi) and (c_poi == c_poa) and len(c_head) == 12
        if not cross_match:
            audit_flags.append(f"Aadhaar mismatch: Header={c_head}, POI={c_poi}, POA={c_poa}")

        # 2. Aadhaar Checksum
        checksum_valid = cls.validate_verhoeff(c_head)
        if not checksum_valid:
            audit_flags.append(f"Aadhaar Verhoeff checksum failed for {c_head}")

        # 3. SIM ICCID
        iccid_valid, iccid_msg = cls.validate_sim_iccid(sim_iccid)
        if not iccid_valid:
            audit_flags.append(f"SIM ICCID invalid: {iccid_msg}")

        # 4. Mobile Number
        mob_valid, mob_msg = cls.validate_mobile_number(allocated_mobile)
        if not mob_valid:
            audit_flags.append(f"Mobile number invalid: {mob_msg}")

        # 5. PIN vs State
        pin_valid, pin_msg = cls.validate_pin_code_state(pin_code, state)
        if not pin_valid:
            audit_flags.append(f"PIN verification warning: {pin_msg}")

        # 6. Physical Evidence Flags
        if not has_photo:
            audit_flags.append("Missing Customer Passport Photo")
        if not has_signature:
            audit_flags.append("Missing Customer Declaration Signature")
        if not has_retailer_stamp:
            audit_flags.append("Missing Retailer Stamp Authorization")

        return {
            "aadhaar_cross_match": cross_match,
            "aadhaar_checksum_valid": checksum_valid,
            "sim_iccid_valid": iccid_valid,
            "mobile_number_valid": mob_valid,
            "pin_code_valid": pin_valid,
            "customer_photo_detected": has_photo,
            "customer_signature_detected": has_signature,
            "retailer_stamp_detected": has_retailer_stamp,
            "audit_flags": audit_flags
        }

    @classmethod
    def build_field_extractions(
        cls,
        raw_fields: Dict[str, Dict[str, Any]],
        threshold: float
    ) -> Dict[str, FieldExtraction]:
        """Wraps all raw extracted fields into typed FieldExtractions and flags low-confidence items."""
        processed: Dict[str, FieldExtraction] = {}

        for name, data in raw_fields.items():
            val = data.get("value")
            conf = float(data.get("confidence", 1.0))
            bbox = data.get("bbox")
            nlp_type = data.get("nlp_entity_type")
            custom_error = data.get("custom_error")

            if custom_error:
                status = FieldStatus.FLAGGED_MANUAL_REVIEW
                reason = custom_error
            elif conf < threshold:
                status = FieldStatus.FLAGGED_MANUAL_REVIEW
                reason = f"Extraction confidence {conf:.2f} is below acceptance threshold {threshold:.2f}"
            else:
                status = FieldStatus.VERIFIED
                reason = None

            processed[name] = FieldExtraction(
                field_name=name,
                value=val,
                confidence=round(conf, 4),
                threshold=threshold,
                status=status,
                nlp_entity_type=nlp_type,
                bounding_box=bbox,
                review_reason=reason
            )

        return processed

    @classmethod
    def evaluate_decision_and_queue(
        cls,
        fields: Dict[str, FieldExtraction],
        evidence_crops: Dict[str, str],
        audit: AuditVerification,
        threshold: float
    ) -> Tuple[DecisionStatus, float, ManualReviewQueue]:
        """
        Human-In-The-Loop (HITL) Evaluator:
        If overall confidence is below threshold, or any critical compliance field fails validation,
        maps the form to MAP_TO_MANUAL_REVIEW and builds the visual canvas queue.
        """
        all_confidences = [f.confidence for f in fields.values()]
        overall_conf = round(sum(all_confidences) / max(1, len(all_confidences)), 4)

        flagged_items: List[ManualReviewItem] = []
        critical_fields = {"aadhaar_number", "sim_iccid", "allocated_mobile_number", "customer_name", "poi_doc_number"}

        for name, f in fields.items():
            if f.status == FieldStatus.FLAGGED_MANUAL_REVIEW:
                crop_path = evidence_crops.get(name) or evidence_crops.get(name.replace("allocated_", ""))
                suggested = None
                if "pin_code" in name and not audit.pin_code_valid:
                    suggested = "530001 (Visakhapatnam AP Central)"
                elif "aadhaar" in name and not audit.aadhaar_cross_match:
                    suggested = "Recheck Aadhaar in POI section"

                flagged_items.append(
                    ManualReviewItem(
                        field_name=name,
                        extracted_value=f.value,
                        confidence=f.confidence,
                        threshold=threshold,
                        status=f.status,
                        bounding_box=f.bounding_box,
                        crop_image_path=crop_path,
                        reason=f.review_reason or f"Confidence {f.confidence:.2f} < {threshold:.2f}",
                        suggested_correction=suggested
                    )
                )

        # Check physical evidence flags
        if not audit.customer_photo_detected:
            flagged_items.append(
                ManualReviewItem(
                    field_name="customer_photo",
                    extracted_value=None,
                    confidence=0.0,
                    threshold=threshold,
                    status=FieldStatus.FLAGGED_MANUAL_REVIEW,
                    crop_image_path=evidence_crops.get("customer_photo"),
                    reason="Missing Customer Passport Photo in top-right box"
                )
            )

        if not audit.customer_signature_detected:
            flagged_items.append(
                ManualReviewItem(
                    field_name="customer_signature",
                    extracted_value=None,
                    confidence=0.0,
                    threshold=threshold,
                    status=FieldStatus.FLAGGED_MANUAL_REVIEW,
                    crop_image_path=evidence_crops.get("customer_signature"),
                    reason="Customer declaration signature not detected or faint ink"
                )
            )

        if not audit.retailer_stamp_detected:
            flagged_items.append(
                ManualReviewItem(
                    field_name="retailer_stamp",
                    extracted_value=None,
                    confidence=0.0,
                    threshold=threshold,
                    status=FieldStatus.FLAGGED_MANUAL_REVIEW,
                    crop_image_path=evidence_crops.get("retailer_stamp"),
                    reason="Official retailer authorization rubber stamp missing"
                )
            )

        # Decide Decision Status
        has_critical_failure = any(item.field_name in critical_fields for item in flagged_items)
        has_fraud_risk = not audit.aadhaar_cross_match or not audit.sim_iccid_valid

        if has_fraud_risk:
            decision = DecisionStatus.MAP_TO_MANUAL_REVIEW
            escalation = "CRITICAL_FRAUD_RISK"
            instructions = "URGENT FRAUD AUDIT: Aadhaar cross-section mismatch or invalid Telecom SIM ICCID detected."
        elif len(flagged_items) > 0 or overall_conf < threshold:
            decision = DecisionStatus.MAP_TO_MANUAL_REVIEW
            escalation = "HIGH" if has_critical_failure else "MEDIUM"
            instructions = f"Operator attention required: {len(flagged_items)} field(s) flagged below {threshold:.0%} confidence or failed validation."
        else:
            decision = DecisionStatus.AUTO_APPROVED
            escalation = "NONE"
            instructions = "All fields passed automated telecom regulatory audit and confidence thresholds."

        queue = ManualReviewQueue(
            requires_human_review=(decision == DecisionStatus.MAP_TO_MANUAL_REVIEW),
            escalation_level=escalation,
            total_flagged_fields=len(flagged_items),
            items_to_review=flagged_items,
            reviewer_instructions=instructions
        )

        return decision, overall_conf, queue
