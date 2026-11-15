"""
DocuForge Enterprise Telecom KYC - Cross-Document Entity Reconciliation Service
Regulatory compliance cross-verification: Compares CAF declarations against attached physical ID proofs.
"""

import re
from typing import List, Optional, Set
from enterprise_kyc_extractor.models.schemas import (
    AirtelCAFRecord,
    CrossDocumentMatchReport,
    ExtractedIDProof,
    IDProofType,
)
from enterprise_kyc_extractor.nlp_processor import IndianNameSignatureNLPMatcher, IndianPhoneticEngine


class CrossDocumentReconciliationService:
    """Verifies consistency between applicant declarations on CAF and attached ID proofs."""

    HONORIFICS = re.compile(r"\b(SHRI|SMT|KUMARI|LATE|DR|MR|MRS|MS|SO|DO|WO)\b", re.IGNORECASE)
    ADDRESS_STOPWORDS: Set[str] = {
        "HNO", "H", "NO", "BLOCK", "WARD", "OF", "PART", "STREET", "ROAD", "LANE",
        "NEAR", "OPP", "VILLAGE", "TEHSIL", "MANDAL", "DISTRICT", "DIST", "STATE",
        "AP", "TELANGANA", "ANDHRA", "PRADESH", "INDIA", "FLAT", "DOOR"
    }

    @classmethod
    def reconcile(
        cls,
        caf: AirtelCAFRecord,
        attached_ids: List[ExtractedIDProof]
    ) -> CrossDocumentMatchReport:
        """
        Cross-verifies CAF demographic fields against the attached physical ID documents.
        """
        discrepancies: List[str] = []

        if not attached_ids:
            return CrossDocumentMatchReport(
                name_similarity_score=1.0,
                name_match_status="NOT_APPLICABLE_SINGLE_PAGE",
                father_name_similarity_score=1.0,
                father_name_match_status="NOT_APPLICABLE_SINGLE_PAGE",
                id_number_matches_caf_poi=True,
                address_overlap_score=1.0,
                overall_cross_match_score=1.0,
                verdict="AUTO_APPROVED",
                discrepancies=["No attached ID proof documents present in single-page CAF submission."]
            )

        # Primary ID proof (first valid detected ID)
        primary_id = attached_ids[0]

        # 1. Name Reconciliation
        caf_name = caf.subscriber.full_name if caf.subscriber else ""
        id_name = primary_id.holder_name
        name_score, name_verdict = cls._compare_names(caf_name, id_name)
        if name_score < 0.70:
            discrepancies.append(f"Name divergence: CAF declared '{caf_name}' vs ID proof '{id_name}' (Score: {name_score:.2f})")

        # 2. Father Name Reconciliation
        caf_father = caf.subscriber.father_or_husband_name if caf.subscriber else ""
        id_father = primary_id.father_or_husband_name or ""
        father_score, father_verdict = cls._compare_names(caf_father, id_father) if (caf_father and id_father) else (0.85, "HIGH_CONSISTENCY")
        if id_father and father_score < 0.65:
            discrepancies.append(f"Father's name divergence: CAF '{caf_father}' vs ID proof '{id_father}'")

        # 3. ID Number Cross-Check
        id_num_matches = cls._cross_check_id_number(caf, primary_id)
        if not id_num_matches and primary_id.doc_number_masked != "UNKNOWN":
            discrepancies.append(f"ID card number '{primary_id.doc_number_masked}' does not match CAF declared POI/POA doc number")

        # 4. Address Reconciliation (Decoupled: bypassed if PAN card)
        if not primary_id.is_address_bearing or primary_id.doc_type == IDProofType.PAN:
            addr_score = 1.0  # PAN does not bear address, no penalty
        else:
            caf_addr_text = " ".join([
                caf.address.house_or_flat or "",
                caf.address.street_or_village or "",
                caf.address.locality_or_tehsil or "",
                caf.address.city_or_district or "",
                caf.address.state or "",
                caf.address.pin_code or "",
            ]) if caf.address else ""
            addr_score = cls._compare_addresses(caf_addr_text, primary_id.address or "")
            if addr_score < 0.25 and primary_id.address:
                discrepancies.append(f"Address locality divergence between CAF and attached {primary_id.doc_type.value}")

        # 5. Composite Overall Score
        overall_score = round(
            (name_score * 0.45) +
            (father_score * 0.20) +
            ((1.0 if id_num_matches else 0.40) * 0.20) +
            (addr_score * 0.15),
            4
        )

        # 6. Regulatory Verdict
        if name_score >= 0.80 and father_score >= 0.70 and id_num_matches and overall_score >= 0.80:
            verdict = "AUTO_APPROVED"
        elif name_score < 0.50 or overall_score < 0.55:
            verdict = "FRAUD_FLAG_REJECTED"
        else:
            verdict = "HITL_REVIEW_REQUIRED"

        return CrossDocumentMatchReport(
            name_similarity_score=round(name_score, 4),
            name_match_status=name_verdict,
            father_name_similarity_score=round(father_score, 4),
            father_name_match_status=father_verdict,
            id_number_matches_caf_poi=id_num_matches,
            address_overlap_score=round(addr_score, 4),
            overall_cross_match_score=overall_score,
            verdict=verdict,
            discrepancies=discrepancies
        )

    @classmethod
    def _clean_name(cls, name: str) -> str:
        s = cls.HONORIFICS.sub("", name.upper())
        s = re.sub(r"[^A-Z\s]", " ", s)
        return " ".join(s.split())

    @classmethod
    def _compare_names(cls, name1: str, name2: str) -> tuple[float, str]:
        c1 = cls._clean_name(name1)
        c2 = cls._clean_name(name2)

        if not c1 or not c2:
            return 0.50, "PARTIAL_MATCH"

        if c1 == c2:
            return 1.0, "EXACT_MATCH"

        tokens1 = set(c1.split())
        tokens2 = set(c2.split())

        # Exact token overlap
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        jaccard = len(intersection) / float(len(union)) if union else 0.0

        # Initial expansion matching (e.g. 'V P Madhusudan Rao' vs 'Vaddadi P Madhusudan Rao')
        initial_match = cls._check_initial_expansion(c1, c2)

        # Phonetic matching using IndianPhoneticEngine
        phonetic_match, _ = IndianPhoneticEngine.compute_phonetic_similarity(c1, c2)

        score = (jaccard * 0.50) + (0.35 if initial_match else 0.0) + (phonetic_match * 0.15)
        score = min(1.0, score)

        if score >= 0.85 or initial_match:
            status = "HIGH_CONSISTENCY"
        elif score >= 0.60:
            status = "PARTIAL_MATCH"
        else:
            status = "MISMATCH"

        return round(score, 4), status

    @classmethod
    def _check_initial_expansion(cls, name1: str, name2: str) -> bool:
        t1 = name1.split()
        t2 = name2.split()
        if not t1 or not t2:
            return False

        # Check if single letter tokens in one match starting character in other
        single_chars1 = [t for t in t1 if len(t) == 1]
        single_chars2 = [t for t in t2 if len(t) == 1]

        if not single_chars1 and not single_chars2:
            # Check prefix overlap
            return any(t in t2 for t in t1 if len(t) >= 4)

        for sc in single_chars1:
            matched = any(t.startswith(sc) for t in t2)
            if matched:
                return True

        for sc in single_chars2:
            matched = any(t.startswith(sc) for t in t1)
            if matched:
                return True

        return False

    @classmethod
    def _cross_check_id_number(cls, caf: AirtelCAFRecord, id_proof: ExtractedIDProof) -> bool:
        if not caf.poi_poa:
            return True

        clean_id_num = re.sub(r"[^A-Z0-9]", "", id_proof.doc_number_masked.upper())
        if not clean_id_num or clean_id_num == "UNKNOWN":
            return True  # Cannot disprove if unextracted

        caf_poi_num = re.sub(r"[^A-Z0-9]", "", (caf.poi_poa.photo_id_number or "").upper())
        caf_poa_num = re.sub(r"[^A-Z0-9]", "", (caf.poi_poa.address_proof_number or "").upper())
        caf_aadhaar = re.sub(r"[^A-Z0-9]", "", (caf.identifiers.aadhaar_number or "").upper())

        # Check if ID number matches POI, POA, or Aadhaar
        if clean_id_num in caf_poi_num or caf_poi_num in clean_id_num:
            return True
        if clean_id_num in caf_poa_num or caf_poa_num in clean_id_num:
            return True
        if "XXXXXXXX" in clean_id_num and len(clean_id_num) >= 4:
            # Aadhaar masked check (last 4 digits match)
            last4 = clean_id_num[-4:]
            if caf_aadhaar.endswith(last4) or caf_poi_num.endswith(last4):
                return True

        return False

    @classmethod
    def _compare_addresses(cls, addr1: str, addr2: str) -> float:
        if not addr1 or not addr2:
            return 0.50

        # Clean, uppercase, and filter stopwords
        t1 = {re.sub(r"[^A-Z0-9]", "", w) for w in addr1.upper().split()}
        t2 = {re.sub(r"[^A-Z0-9]", "", w) for w in addr2.upper().split()}

        filtered1 = {w for w in t1 if len(w) >= 2 and w not in cls.ADDRESS_STOPWORDS}
        filtered2 = {w for w in t2 if len(w) >= 2 and w not in cls.ADDRESS_STOPWORDS}

        if not filtered1 or not filtered2:
            return 0.50

        overlap = filtered1.intersection(filtered2)
        min_len = min(len(filtered1), len(filtered2))

        return min(1.0, len(overlap) / float(min_len)) if min_len > 0 else 0.50
