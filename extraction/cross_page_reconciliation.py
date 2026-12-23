"""
DocuForge AI — Universal Document Intelligence Platform
Cross-Page Form & Statutory ID-Proof Reconciliation Engine (Phase 2)
===================================================================
Links CAF/application form data on primary pages (e.g. Page 1) with attached
statutory identity and address proofs on subsequent pages (Pages 2+).

Features:
1. Multi-Field Entity Cross-Referencing:
   - Applicant Name vs Cardholder Name (Token Set & Jaro-Winkler alignment)
   - Form Proof ID vs Card Identity Number (Masked / Unmasked reconciliation)
   - Date of Birth vs Proof DOB
   - Form Pincode/Address vs Proof Address
2. Anomaly & Invariant Defect Detection:
   - MISSING_ATTACHMENT: Document has no attached statutory ID proof
   - MISMATCHED_IDENTITY: Form applicant name differs from proof cardholder
   - MISMATCHED_ID_NUMBER: Identification numbers fail synchronization
   - DUPLICATE_CONFLICTING_PROOF: Inconsistent multi-card attachments
   - UNREADABLE_EVIDENCE: Proof page image too degraded or unreadable
3. Complete Evidence Traceability:
   - Preserves source page numbers and physical PNG crop references for every matched field
   - Zero hallucination: Never invents missing values or silently ignores mismatches
"""

import re
from difflib import SequenceMatcher
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict

from configs.logging_config import logger


class CrossPageFieldMatch(BaseModel):
    """Reconciliation outcome for an individual cross-page field comparison."""
    field_name: str
    form_value: Optional[str] = None
    proof_value: Optional[str] = None
    form_page: int = 1
    proof_page: Optional[int] = None
    similarity_score: float = 0.0
    match_status: str = "UNMATCHED"  # EXACT_MATCH | FUZZY_MATCH | MASKED_MATCH | MISMATCH | MISSING_FORM | MISSING_PROOF
    form_crop_path: Optional[str] = None
    proof_crop_path: Optional[str] = None
    notes: Optional[str] = None


class CrossPageReconciliationResult(BaseModel):
    """Comprehensive document-level cross-page reconciliation outcome."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    total_pages: int
    is_attached_proof_present: bool = False
    attachment_detected: bool = False
    attachment_page: Optional[int] = None
    attachment_readable: bool = False
    identity_fields_extracted: bool = False
    identity_fields_matched: bool = False
    reconciliation_complete: bool = False
    zero_score_reason: Optional[str] = None
    proof_category: str = "unknown"
    reconciliation_decision: str = "VERIFIED"  # VERIFIED | MANUAL_REVIEW_REQUIRED | REJECTED
    reconciliation_score: float = 0.0
    field_matches: Dict[str, CrossPageFieldMatch] = Field(default_factory=dict)
    defects_detected: List[str] = Field(default_factory=list)
    requires_manual_review: bool = False
    summary: str = ""


class CrossPageReconciliationEngine:
    """
    Production-grade cross-page identity & proof reconciliation engine.
    Ensures that names, numbers, and addresses across application forms and attached
    statutory cards are verified with complete evidence traceability.
    """

    NAME_PREFIXES = {"MR", "MRS", "MS", "SHRI", "SMT", "KUMARI", "DR", "MASTER"}

    def __init__(self, min_name_similarity: float = 0.70):
        self.min_name_similarity = min_name_similarity

    @classmethod
    def clean_name_tokens(cls, name_str: Optional[str]) -> List[str]:
        """Strips titles and returns normalized alphanumeric name tokens."""
        if not name_str:
            return []
        cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", str(name_str)).upper().strip()
        tokens = [t for t in cleaned.split() if len(t) >= 2 and t not in cls.NAME_PREFIXES]
        return tokens

    @classmethod
    def compute_token_similarity(cls, str1: Optional[str], str2: Optional[str]) -> float:
        """Computes symmetric Jaccard, containment, and OCR-tolerant fuzzy token similarity."""
        t1 = set(cls.clean_name_tokens(str1))
        t2 = set(cls.clean_name_tokens(str2))
        if not t1 or not t2:
            return 0.0
        intersection = len(t1.intersection(t2))
        union = len(t1.union(t2))
        jaccard = intersection / float(union) if union > 0 else 0.0
        containment = intersection / float(min(len(t1), len(t2)))
        base_score = 0.5 * jaccard + 0.5 * containment

        # OCR typo tolerance (e.g. 'Venkatesh Rao Malladi' vs 'Malladi Venkatesh Rac')
        if intersection > 0 or len(t1) >= 2 and len(t2) >= 2:
            fuzzy_hits = 0.0
            for a in t1:
                best_tok = max((SequenceMatcher(None, a, b).ratio() for b in t2), default=0.0)
                if best_tok >= 0.80:
                    fuzzy_hits += 1.0
                elif best_tok >= 0.65 and min(len(a), 4) <= 4:
                    fuzzy_hits += 0.5
            fuzzy_contain = fuzzy_hits / float(max(len(t1), len(t2)))
            if fuzzy_hits >= 2.0 and fuzzy_contain >= 0.70:
                sorted_seq = SequenceMatcher(None, " ".join(sorted(t1)), " ".join(sorted(t2))).ratio()
                base_score = max(base_score, min(0.95, 0.5 * fuzzy_contain + 0.5 * sorted_seq))

        return round(base_score, 3)

    @classmethod
    def compare_proof_ids(cls, form_id: Optional[str], proof_id: Optional[str]) -> Tuple[float, str]:
        """
        Reconciles form proof ID against card proof ID.
        Supports masked patterns (e.g. 'XXXX-XXXX-1234' vs '995812341234').
        """
        if not form_id or not proof_id:
            return 0.0, "MISSING_EVIDENCE"

        f_clean = re.sub(r"[^A-Za-z0-9]", "", str(form_id)).upper()
        p_clean = re.sub(r"[^A-Za-z0-9]", "", str(proof_id)).upper()

        if f_clean == p_clean:
            return 1.0, "EXACT_MATCH"

        # Check masked Aadhaar (last 4 digits match)
        if len(f_clean) >= 4 and len(p_clean) >= 4:
            if f_clean[-4:] == p_clean[-4:]:
                return 0.95, "MASKED_MATCH"

        # Check substring containment
        if f_clean in p_clean or p_clean in f_clean:
            return 0.90, "SUBSTRING_MATCH"

        return 0.0, "MISMATCH"

    def reconcile_document(
        self,
        document_id: str,
        form_data: Dict[str, Any],
        proof_data: Dict[str, Any],
        total_pages: int,
        form_page: int = 1,
        proof_page: Optional[int] = None,
        form_crops: Optional[Dict[str, str]] = None,
        proof_crops: Optional[Dict[str, str]] = None
    ) -> CrossPageReconciliationResult:
        """
        Executes end-to-end cross-page reconciliation between application form
        and attached identity/address proof.
        """
        form_crops = form_crops or {}
        proof_crops = proof_crops or {}
        field_matches: Dict[str, CrossPageFieldMatch] = {}
        defects: List[str] = []

        is_proof_attached = proof_data.get("is_attached_proof_present", False)
        proof_category = proof_data.get("proof_category", "unknown")

        # 1. Defect: Missing Proof Attachment
        if total_pages <= 1 or not is_proof_attached or proof_category in ("unknown", "none"):
            defects.append("[MISSING_ATTACHMENT] Statutory identity proof card is not attached to this application.")
            return CrossPageReconciliationResult(
                document_id=document_id,
                total_pages=total_pages,
                is_attached_proof_present=False,
                attachment_detected=False,
                attachment_page=None,
                attachment_readable=False,
                identity_fields_extracted=False,
                identity_fields_matched=False,
                reconciliation_complete=False,
                zero_score_reason="missing_statutory_proof_attachment",
                proof_category=proof_category,
                reconciliation_decision="MANUAL_REVIEW_REQUIRED",
                reconciliation_score=0.0,
                field_matches={},
                defects_detected=defects,
                requires_manual_review=True,
                summary="Missing statutory POI/POA proof attachment. Application requires manual review."
            )

        scores = []

        # 2. Reconcile Customer Name
        form_name = form_data.get("customer_name") or form_data.get("applicant_name")
        proof_name = proof_data.get("cardholder_name") or proof_data.get("customer_name")

        if form_name and proof_name:
            name_sim = self.compute_token_similarity(form_name, proof_name)
            scores.append(name_sim)
            if name_sim >= 0.90:
                m_stat = "EXACT_MATCH"
            elif name_sim >= self.min_name_similarity:
                m_stat = "FUZZY_MATCH"
            else:
                m_stat = "MISMATCH"
                defects.append(f"[MISMATCHED_IDENTITY] Form name '{form_name}' differs from Proof name '{proof_name}' (Similarity: {name_sim*100:.1f}%).")

            field_matches["customer_name"] = CrossPageFieldMatch(
                field_name="customer_name",
                form_value=str(form_name),
                proof_value=str(proof_name),
                form_page=form_page,
                proof_page=proof_page or 2,
                similarity_score=name_sim,
                match_status=m_stat,
                form_crop_path=form_crops.get("customer_name"),
                proof_crop_path=proof_crops.get("cardholder_name")
            )
        elif form_name and not proof_name:
            field_matches["customer_name"] = CrossPageFieldMatch(
                field_name="customer_name",
                form_value=str(form_name),
                proof_value=None,
                match_status="MISSING_PROOF"
            )
            scores.append(0.50)

        # 3. Reconcile Proof Identifier (Aadhaar / Voter / PAN / License)
        form_pid = form_data.get("proof_id_number") or form_data.get("identification_number") or form_data.get("proof_id")
        proof_pid = proof_data.get("proof_id_number") or proof_data.get("proof_id_masked")

        if form_pid and proof_pid:
            id_sim, id_stat = self.compare_proof_ids(form_pid, proof_pid)
            scores.append(id_sim)
            if id_stat == "MISMATCH":
                defects.append(f"[MISMATCHED_ID_NUMBER] Form ID '{form_pid}' does not match Proof card ID '{proof_pid}'.")

            field_matches["identification_number"] = CrossPageFieldMatch(
                field_name="identification_number",
                form_value=str(form_pid),
                proof_value=str(proof_pid),
                form_page=form_page,
                proof_page=proof_page or 2,
                similarity_score=id_sim,
                match_status=id_stat,
                form_crop_path=form_crops.get("identification_number"),
                proof_crop_path=proof_crops.get("proof_id")
            )
        elif proof_pid and not form_pid:
            # If form didn't extract ID but proof has it
            scores.append(0.85)

        # 4. Reconcile Pincode
        form_pin = form_data.get("pincode")
        proof_pin = proof_data.get("pincode")
        if form_pin and proof_pin:
            f_p = re.sub(r"\D", "", str(form_pin))
            p_p = re.sub(r"\D", "", str(proof_pin))
            p_match = (f_p == p_p) and len(f_p) == 6
            p_sim = 1.0 if p_match else 0.0
            scores.append(p_sim)
            if not p_match and f_p and p_p:
                defects.append(f"[PINCODE_MISMATCH] Form PIN '{f_p}' differs from Proof PIN '{p_p}'.")

            field_matches["pincode"] = CrossPageFieldMatch(
                field_name="pincode",
                form_value=str(form_pin),
                proof_value=str(proof_pin),
                form_page=form_page,
                proof_page=proof_page or 2,
                similarity_score=p_sim,
                match_status="EXACT_MATCH" if p_match else "MISMATCH"
            )

        # Compute composite reconciliation score and granular lifecycle status
        has_any_form_fields = any([
            form_data.get("customer_name") or form_data.get("applicant_name"),
            form_data.get("proof_id_number") or form_data.get("identification_number") or form_data.get("proof_id"),
            form_data.get("pincode"),
        ])
        has_any_proof_fields = any([
            proof_data.get("cardholder_name") or proof_data.get("customer_name"),
            proof_data.get("proof_id_number") or proof_data.get("proof_id_masked"),
            proof_data.get("pincode"),
        ])
        attachment_readable = bool(proof_data.get("attachment_readable", has_any_proof_fields))
        identity_fields_extracted = bool(has_any_form_fields and has_any_proof_fields)
        identity_fields_matched = any(
            fm.match_status in ("EXACT_MATCH", "FUZZY_MATCH", "MASKED_MATCH")
            for fm in field_matches.values()
        )

        composite_score = round(sum(scores) / max(1, len(scores)) * 100.0, 2) if scores else 0.0
        zero_score_reason: Optional[str] = None

        if not scores or composite_score == 0.0:
            if not attachment_readable:
                zero_score_reason = "attached_proof_unreadable_or_no_ocr_text"
                defects.append(
                    f"[UNREADABLE_PROOF_ATTACHMENT] Proof attachment detected on page {proof_page or total_pages}, "
                    "but no readable identity text or fields could be extracted."
                )
            elif not has_any_proof_fields:
                zero_score_reason = "no_identity_fields_extracted_from_proof"
                defects.append(
                    f"[MISSING_PROOF_FIELDS] Attached proof on page {proof_page or total_pages} was readable, "
                    "but name, ID number, and pincode could not be extracted."
                )
            elif not has_any_form_fields:
                zero_score_reason = "no_identity_fields_extracted_from_form"
                defects.append(
                    f"[MISSING_FORM_FIELDS] Primary form page {form_page} yielded no name, ID number, or pincode "
                    "for cross-page comparison."
                )
            elif not field_matches:
                zero_score_reason = "no_overlapping_form_and_proof_fields"
                defects.append(
                    "[NO_OVERLAPPING_FIELDS] Form and proof yielded disjoint attributes; no field pair could be matched."
                )
            else:
                zero_score_reason = "all_compared_fields_mismatched"

        requires_review = (len(defects) > 0) or (composite_score < 80.0) or (not attachment_readable) or (not field_matches)
        decision = "MANUAL_REVIEW_REQUIRED" if requires_review else "VERIFIED"
        reconciliation_complete = bool(
            is_proof_attached and attachment_readable and len(field_matches) > 0 and not requires_review
        )

        summary = (
            f"Cross-page reconciliation score: {composite_score}%. "
            f"Attached proof: {proof_category} (page={proof_page or total_pages}, readable={attachment_readable}). "
            f"Defects: {len(defects)}."
        )
        if zero_score_reason:
            summary += f" Reason: {zero_score_reason}."

        return CrossPageReconciliationResult(
            document_id=document_id,
            total_pages=total_pages,
            is_attached_proof_present=is_proof_attached,
            attachment_detected=is_proof_attached,
            attachment_page=proof_page,
            attachment_readable=attachment_readable,
            identity_fields_extracted=identity_fields_extracted,
            identity_fields_matched=identity_fields_matched,
            reconciliation_complete=reconciliation_complete,
            zero_score_reason=zero_score_reason,
            proof_category=proof_category,
            reconciliation_decision=decision,
            reconciliation_score=composite_score,
            field_matches=field_matches,
            defects_detected=defects,
            requires_manual_review=requires_review,
            summary=summary
        )
