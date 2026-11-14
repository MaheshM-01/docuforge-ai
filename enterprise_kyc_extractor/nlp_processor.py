"""
DocuForge Enterprise Telecom KYC - Advanced NLP Subsystem
Handles Indian name-to-signature consistency, initialism resolution, address chunking, and bilingual script detection.
"""

from difflib import SequenceMatcher
import re
from typing import Dict, List, Tuple, Optional


class IndianNameSignatureNLPMatcher:
    """
    Advanced NLP matcher for Indian names across forms, signatures, and Form 60 declarations.
    Handles:
    1. Initialism expansion: 'V K Prasad' -> 'Vaddadi Kanaka Prasad'
    2. Surname-drop signatures: 'Kankaprasad' vs 'Vaddadi Kanaka Prasad' (signing given + middle name)
    3. Cursive signature fuzzy string matching
    """

    @classmethod
    def compute_similarity(cls, printed_full_name: str, signature_text: str) -> Tuple[float, str]:
        p_clean = re.sub(r"[^A-Za-z\s]", "", printed_full_name).upper().strip()
        s_clean = re.sub(r"[^A-Za-z\s]", "", signature_text).upper().strip()

        if not p_clean or not s_clean:
            return 0.0, "Empty name or signature text"

        # Direct string equality check
        if p_clean == s_clean:
            return 1.0, "Exact match"

        p_tokens = p_clean.split()
        s_tokens = s_clean.split()

        # Check 1: Initialism match (e.g. 'V K PRASAD' vs 'VADDADI KANAKA PRASAD')
        if len(s_tokens) >= 2 and all(len(t) == 1 for t in s_tokens[:-1]):
            initials_match = True
            for i in range(len(s_tokens) - 1):
                if i < len(p_tokens) and s_tokens[i][0] != p_tokens[i][0]:
                    initials_match = False
                    break
            last_match = SequenceMatcher(None, s_tokens[-1], p_tokens[-1]).ratio() > 0.80
            if initials_match and last_match:
                return 0.95, f"Initialism match verified: '{s_clean}' matches '{p_clean}'"

        # Check 2: Compare signature against full name and subsets (e.g. given name + middle name, dropping surname)
        p_concat = "".join(p_tokens)
        s_concat = "".join(s_tokens)
        ratios = [SequenceMatcher(None, p_concat, s_concat).ratio()]

        # If name has 3 tokens (e.g. VADDADI, KANAKA, PRASAD), check tokens without surname
        if len(p_tokens) >= 2:
            # First + Middle without Last
            ratios.append(SequenceMatcher(None, "".join(p_tokens[1:]), s_concat).ratio())
            # First + Last without Middle
            ratios.append(SequenceMatcher(None, p_tokens[0] + p_tokens[-1], s_concat).ratio())
            # Middle + Last
            ratios.append(SequenceMatcher(None, "".join(p_tokens[:-1]), s_concat).ratio())

        # Check token overlaps
        for pt in p_tokens:
            for st in s_tokens:
                ratios.append(SequenceMatcher(None, pt, st).ratio())

        final_score = max(ratios)

        if final_score >= 0.80:
            verdict = "High consistency: Signature tokens verified against subscriber name"
        elif final_score >= 0.60:
            verdict = "Moderate consistency: Partial token match, recommended manual review"
        else:
            verdict = "Discrepancy: Signature diverges significantly from printed subscriber name"

        return round(final_score, 4), verdict


class AddressNLPParser:
    """
    Parses unstructured and semi-structured Indian address fields into standard Postal KYC entities.
    """

    INDIAN_CITIES_CANONICAL = {
        "VISAKHAPATNAM": ["VIZAG", "VSP", "WALTAIR", "VISAKHAPATNAM"],
        "VIJAYAWADA": ["BZA", "VIJAYAWADA", "BEZWADA"],
        "HYDERABAD": ["HYD", "HYDERABAD", "SECUNDERABAD"],
        "CHENNAI": ["MADRAS", "CHENNAI", "MS"],
        "BENGALURU": ["BANGALORE", "BLR", "BENGALURU"],
        "MUMBAI": ["BOMBAY", "MUMBAI"],
    }

    @classmethod
    def canonicalize_city(cls, raw_city: str) -> Tuple[str, float]:
        clean = re.sub(r"[^A-Za-z\s]", "", raw_city).upper().strip()
        for canonical, aliases in cls.INDIAN_CITIES_CANONICAL.items():
            for alias in aliases:
                ratio = SequenceMatcher(None, clean, alias).ratio()
                if ratio >= 0.80:
                    return canonical, round(ratio, 4)
        return clean, 0.70

    @classmethod
    def decompose_address(
        cls,
        house: str,
        street: str,
        locality: str,
        city: str,
        state: str,
        pin: str
    ) -> Dict[str, str]:
        canon_city, _ = cls.canonicalize_city(city)
        return {
            "door_number": house.strip(),
            "street_name": street.strip(),
            "locality_or_landmark": locality.strip(),
            "city_district": canon_city,
            "state_jurisdiction": state.strip(),
            "postal_pincode": "".join(filter(str.isdigit, pin))
        }


from enterprise_kyc_extractor.core.interfaces import INLPIntelligence


class BilingualScriptDetector:
    """
    Detects presence of regional Indian language scripts (Telugu, Hindi, Tamil) alongside English.
    """

    TELUGU_RANGE = (0x0C00, 0x0C7F)
    DEVANAGARI_RANGE = (0x0900, 0x097F)
    TAMIL_RANGE = (0x0B80, 0x0BFF)

    @classmethod
    def detect_scripts(cls, text: str) -> List[str]:
        detected = set()
        for char in text:
            code = ord(char)
            if 0x0041 <= code <= 0x005A or 0x0061 <= code <= 0x007A:
                detected.add("Latin (English)")
            elif cls.TELUGU_RANGE[0] <= code <= cls.TELUGU_RANGE[1]:
                detected.add("Telugu (తెలుగు)")
            elif cls.DEVANAGARI_RANGE[0] <= code <= cls.DEVANAGARI_RANGE[1]:
                detected.add("Devanagari (Hindi/Sanskrit)")
            elif cls.TAMIL_RANGE[0] <= code <= cls.TAMIL_RANGE[1]:
                detected.add("Tamil (தமிழ்)")

        return sorted(list(detected)) if detected else ["Latin (English)"]


class NLPIntelligenceService(INLPIntelligence):
    """Unified service implementing INLPIntelligence interface for production telecom processing."""

    def verify_name_signature_consistency(
        self,
        full_name: str,
        signature_tokens: List[str]
    ) -> Tuple[float, str]:
        sig_str = " ".join(signature_tokens)
        return IndianNameSignatureNLPMatcher.compute_similarity(full_name, sig_str)

    def parse_indian_address(self, raw_address: str) -> Dict[str, str]:
        parts = [p.strip() for p in raw_address.split(",") if p.strip()]
        house = parts[0] if len(parts) > 0 else ""
        street = parts[1] if len(parts) > 1 else ""
        locality = parts[2] if len(parts) > 2 else ""
        city = parts[3] if len(parts) > 3 else ""
        state = parts[4] if len(parts) > 4 else "Andhra Pradesh"
        pin = parts[5] if len(parts) > 5 else "530001"
        return AddressNLPParser.decompose_address(house, street, locality, city, state, pin)

    def detect_scripts(self, text: str) -> List[str]:
        return BilingualScriptDetector.detect_scripts(text)
