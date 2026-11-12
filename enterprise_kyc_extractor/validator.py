"""
DocuForge Enterprise Telecom KYC - Compliance & Cross-Reconciliation Subsystem
Executes Verhoeff checksum on Aadhaar, TRAI SIM ICCID validation, and cross-section audits.
"""

from typing import Tuple, List, Dict, Any


class TelecomKYCValidator:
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
        """
        Validates 19 or 20 digit Telecom SIM ICCID.
        - Must start with 89 (Telecom/ITU-T)
        - Must contain 91 (India country code) -> 8991 prefix
        """
        clean = "".join(filter(str.isdigit, iccid))
        if len(clean) not in (19, 20):
            return False, f"Invalid length {len(clean)} (must be 19 or 20 digits)"

        if not clean.startswith("8991"):
            return False, f"Invalid prefix '{clean[:4]}' (must begin with 8991 for India Telecom)"

        return True, "Valid Telecom ICCID"

    @classmethod
    def validate_mobile_number(cls, mobile: str) -> Tuple[bool, str]:
        """Validates 10-digit Indian Mobile number (starts with 6, 7, 8, 9)."""
        clean = "".join(filter(str.isdigit, mobile))
        if len(clean) != 10:
            return False, f"Invalid mobile length {len(clean)} (must be 10 digits)"

        if clean[0] not in "6789":
            return False, f"Invalid mobile prefix '{clean[0]}' (must start with 6, 7, 8, or 9)"

        return True, "Valid Mobile Number"

    @classmethod
    def validate_pin_code_state(cls, pin: str, state: str) -> Tuple[bool, str]:
        """Verifies if 6-digit postal PIN matches declared state."""
        clean = "".join(filter(str.isdigit, pin))
        if len(clean) != 6:
            return False, f"PIN code must be 6 digits, got {len(clean)}"

        # Postal circles in India: 50-53 = Andhra Pradesh & Telangana
        prefix = int(clean[:2])
        if "andhra" in state.lower() or "telangana" in state.lower():
            if prefix in range(50, 54):
                return True, "PIN code matches state"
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

        # Determine overall KYC decision
        critical_passed = cross_match and iccid_valid and mob_valid and has_photo and has_signature and has_retailer_stamp
        if critical_passed and checksum_valid:
            status = "APPROVED"
            confidence = 0.98
        elif critical_passed and not checksum_valid:
            status = "FLAGGED_REVIEW"
            confidence = 0.85
        else:
            status = "REJECTED"
            confidence = 0.60

        return {
            "aadhaar_cross_match": cross_match,
            "aadhaar_checksum_valid": checksum_valid,
            "sim_iccid_valid": iccid_valid,
            "mobile_number_valid": mob_valid,
            "pin_code_valid": pin_valid,
            "customer_photo_detected": has_photo,
            "customer_signature_detected": has_signature,
            "retailer_stamp_detected": has_retailer_stamp,
            "overall_kyc_status": status,
            "confidence_score": confidence,
            "audit_flags": audit_flags
        }
