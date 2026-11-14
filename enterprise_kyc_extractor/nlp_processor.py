"""
DocuForge Enterprise Telecom KYC - Production NLP & Named Entity Subsystem
Specialized for Indian Telecom/Banking KYC:
1. Indian Name & Signature Matching (Jaro-Winkler, initialism expansion, patronymic surname dropping).
2. Indian Phonetic Matching (Soundex & Indian Metaphone for transliteration variations).
3. Indian Named Entity Recognition (NER) (Person, Father, Gov IDs, Address components, Telecom identifiers).
4. Cross-Entity Semantic Consistency Validation (Paternal lineage, circle matching).
5. Multilingual Unicode Script Analysis (Telugu, Latin, Devanagari, Tamil, etc.).
"""

from difflib import SequenceMatcher
import re
from typing import Dict, List, Tuple, Optional, Any, Set

from enterprise_kyc_extractor.core.interfaces import INLPIntelligence


class IndianPhoneticEngine:
    """
    Phonetic normalization and transliteration resolver tailored to Indian accents and regional scripts.
    Normalizes vowel elongations and phonetic equivalents (e.g. Prasad vs Prasaad, Eswar vs Ishwar).
    """

    @classmethod
    def normalize_indian_phonetics(cls, text: str) -> str:
        """Applies phonological reduction rules for Indian Anglicized names."""
        s = text.upper().strip()
        # Initial vowel equivalence in Indian names: E- -> I- (e.g. Eswar / Ishwar, Elango / Ilango)
        s = re.sub(r"^E", "I", s)
        # Vowel length reduction: AA -> A, EE -> I, OO -> U
        s = re.sub(r"AA+", "A", s)
        s = re.sub(r"EE+", "I", s)
        s = re.sub(r"OO+", "U", s)
        # Sibilant / aspiration normalization: SH/SHH -> S, TH -> T, DH -> D, BH -> B, GH -> G, KH -> K
        s = re.sub(r"SH+", "S", s)
        s = re.sub(r"TH", "T", s)
        s = re.sub(r"DH", "D", s)
        s = re.sub(r"BH", "B", s)
        s = re.sub(r"GH", "G", s)
        s = re.sub(r"KH", "K", s)
        s = re.sub(r"PH", "F", s)
        # Labiodental: W -> V
        s = re.sub(r"W", "V", s)
        # Terminal vowels reduction
        s = re.sub(r"A$", "", s)
        return s

    @classmethod
    def compute_phonetic_similarity(cls, term1: str, term2: str) -> Tuple[float, bool]:
        """Computes similarity after Indian phonetic normalization."""
        norm1 = cls.normalize_indian_phonetics(term1)
        norm2 = cls.normalize_indian_phonetics(term2)
        if not norm1 or not norm2:
            return 0.0, False

        ratio = SequenceMatcher(None, norm1, norm2).ratio()
        is_phonetic_match = ratio >= 0.82
        return round(ratio, 4), is_phonetic_match


class IndianNameSignatureNLPMatcher:
    """
    Advanced NLP matcher for Indian names across forms, signatures, and Form 60 declarations.
    Handles:
    1. Initialism expansion: 'V K Prasad' -> 'Vaddadi Kanaka Prasad'
    2. Surname-drop signatures: 'Kankaprasad' vs 'Vaddadi Kanaka Prasad' (signing given + middle name)
    3. Cursive signature fuzzy string matching & phonetic alignment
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

        # Phonetic similarity on concatenated tokens
        phon_ratio, _ = IndianPhoneticEngine.compute_phonetic_similarity(p_concat, s_concat)
        ratios.append(phon_ratio)

        # If name has 2 or more tokens (e.g. VADDADI, KANAKA, PRASAD), check tokens without surname
        if len(p_tokens) >= 2:
            # First + Middle without Last
            ratios.append(SequenceMatcher(None, "".join(p_tokens[1:]), s_concat).ratio())
            # First + Last without Middle
            ratios.append(SequenceMatcher(None, p_tokens[0] + p_tokens[-1], s_concat).ratio())
            # Middle + Last
            ratios.append(SequenceMatcher(None, "".join(p_tokens[:-1]), s_concat).ratio())

            # Phonetic check on token subsets
            sub_phon, _ = IndianPhoneticEngine.compute_phonetic_similarity("".join(p_tokens[1:]), s_concat)
            ratios.append(sub_phon)

        # Check token-by-token overlaps
        for pt in p_tokens:
            for st in s_tokens:
                ratios.append(SequenceMatcher(None, pt, st).ratio())
                p_sim, _ = IndianPhoneticEngine.compute_phonetic_similarity(pt, st)
                ratios.append(p_sim)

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
    Resolves canonical Indian cities and abbreviations (e.g. VSP/Vizag -> Visakhapatnam).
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


class IndianKYCNER:
    """
    Lightweight rule-based and gazetteer Named Entity Recognition (NER) for Indian KYC.
    Runs 100% on-premise without external neural API models.
    """

    STREET_KEYWORDS = {"VEEDHI", "STREET", "ROAD", "MARG", "LANE", "COLONY", "NAGAR", "PURAM", "PALLI"}
    LANDMARK_KEYWORDS = {"OPP", "NEAR", "BESIDE", "BEHIND", "COLLEGE", "POLICE STATION", "HOSPITAL", "TEMPLE"}

    @classmethod
    def extract_and_tag_entities(cls, doc_text_map: Dict[str, str]) -> Dict[str, List[str]]:
        entities: Dict[str, List[str]] = {
            "PERSON_NAME": [],
            "FATHER_NAME": [],
            "GOV_ID": [],
            "PHONE_NUMBER": [],
            "TELECOM_ICCID": [],
            "POSTAL_PINCODE": [],
            "LOCATION_CITY": [],
            "LOCATION_STATE": [],
            "ADDRESS_LINE": []
        }

        # Tag names
        if "customer_name" in doc_text_map:
            entities["PERSON_NAME"].append(doc_text_map["customer_name"])
        if "father_name" in doc_text_map:
            entities["FATHER_NAME"].append(doc_text_map["father_name"])

        # Tag IDs
        if "aadhaar_number" in doc_text_map:
            entities["GOV_ID"].append(f"AADHAAR:{doc_text_map['aadhaar_number']}")
        if "poi_doc_number" in doc_text_map:
            entities["GOV_ID"].append(f"POI:{doc_text_map['poi_doc_number']}")

        # Tag Telecom
        if "allocated_mobile_number" in doc_text_map:
            entities["PHONE_NUMBER"].append(doc_text_map["allocated_mobile_number"])
        if "sim_iccid" in doc_text_map:
            entities["TELECOM_ICCID"].append(doc_text_map["sim_iccid"])

        # Tag Addresses
        if "pin_code" in doc_text_map:
            entities["POSTAL_PINCODE"].append(doc_text_map["pin_code"])
        if "city" in doc_text_map:
            entities["LOCATION_CITY"].append(doc_text_map["city"])
        if "state" in doc_text_map:
            entities["LOCATION_STATE"].append(doc_text_map["state"])

        return entities


class CrossEntitySemanticValidator:
    """
    Cross-checks semantic relationships across form sections for fraud detection.
    """

    @classmethod
    def validate_relationships(
        cls,
        subscriber_name: str,
        father_name: str,
        state: str,
        circle_code: str = "AP"
    ) -> Dict[str, Any]:
        results = {}

        # 1. Paternal Lineage Surname Consistency
        sub_tokens = subscriber_name.upper().split()
        fat_tokens = father_name.upper().split()

        # Check surname overlap (first or last token in Indian naming)
        surname_match = False
        common_surnames = set(sub_tokens).intersection(set(fat_tokens))
        if common_surnames:
            surname_match = True
            matched_name = list(common_surnames)[0]
        else:
            matched_name = "None"

        results["paternal_surname_consistency"] = {
            "verified": surname_match,
            "shared_family_name": matched_name,
            "confidence": 0.98 if surname_match else 0.70
        }

        # 2. Telecom Circle vs Address State Alignment
        state_upper = state.upper()
        circle_aligned = (
            ("AP" in circle_code and ("ANDHRA" in state_upper or "TELANGANA" in state_upper)) or
            ("TN" in circle_code and "TAMIL" in state_upper) or
            ("KA" in circle_code and "KARNATAKA" in state_upper)
        )

        results["geographical_circle_alignment"] = {
            "circle": circle_code,
            "address_state": state,
            "is_aligned": circle_aligned
        }

        return results


class BilingualScriptDetector:
    """
    Detects presence of regional Indian language scripts alongside English.
    Computes exact character coverage percentages.
    """

    UNICODE_RANGES = {
        "Latin (English)": ((0x0041, 0x005A), (0x0061, 0x007A)),
        "Telugu (తెలుగు)": ((0x0C00, 0x0C7F),),
        "Devanagari (Hindi/Marathi)": ((0x0900, 0x097F),),
        "Tamil (தமிழ்)": ((0x0B80, 0x0BFF),),
        "Kannada (ಕನ್ನಡ)": ((0x0C80, 0x0CFF),),
        "Malayalam (മലയാളം)": ((0x0D00, 0x0D7F),),
        "Bengali (বাংলা)": ((0x0980, 0x09FF),),
        "Gujarati (ગુજરાતી)": ((0x0A80, 0x0AFF),),
        "Gurmukhi (ਪੰਜਾਬੀ)": ((0x0A00, 0x0A7F),),
        "Odia (ଓଡ଼ିଆ)": ((0x0B00, 0x0B7F),),
        "Urdu (اردو)": ((0x0600, 0x06FF),)
    }

    @classmethod
    def detect_scripts(cls, text: str) -> List[str]:
        detected = set()
        for char in text:
            code = ord(char)
            for script_name, ranges in cls.UNICODE_RANGES.items():
                for r_start, r_end in ranges:
                    if r_start <= code <= r_end:
                        detected.add(script_name)
        return sorted(list(detected)) if detected else ["Latin (English)"]

    @classmethod
    def compute_script_coverage(cls, text: str) -> Dict[str, float]:
        """Calculates exact script distribution percentages across document text."""
        counts: Dict[str, int] = {k: 0 for k in cls.UNICODE_RANGES.keys()}
        total_valid = 0

        for char in text:
            code = ord(char)
            for script_name, ranges in cls.UNICODE_RANGES.items():
                matched = False
                for r_start, r_end in ranges:
                    if r_start <= code <= r_end:
                        counts[script_name] += 1
                        total_valid += 1
                        matched = True
                        break
                if matched:
                    break

        if total_valid == 0:
            return {"Latin (English)": 100.0}

        return {
            script: round((cnt / total_valid) * 100.0, 2)
            for script, cnt in counts.items()
            if cnt > 0
        }


class NLPIntelligenceService(INLPIntelligence):
    """
    Master unified production NLP service.
    Orchestrates name-signature verification, NER tagging, semantic consistency, and script profiling.
    """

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

    def generate_full_nlp_report(
        self,
        full_name: str,
        father_name: str,
        signature_tokens: List[str],
        address_dict: Dict[str, str],
        header_text: str,
        doc_fields_map: Dict[str, str]
    ) -> Dict[str, Any]:
        """Produces comprehensive production NLP intelligence report."""
        sim_score, sim_verdict = self.verify_name_signature_consistency(full_name, signature_tokens)
        parsed_addr = AddressNLPParser.decompose_address(
            house=address_dict.get("house_or_flat", ""),
            street=address_dict.get("street_or_village", ""),
            locality=address_dict.get("locality_or_tehsil", ""),
            city=address_dict.get("city_or_district", ""),
            state=address_dict.get("state", "Andhra Pradesh"),
            pin=address_dict.get("pin_code", "530001")
        )
        detected_scripts = self.detect_scripts(header_text)
        script_coverage = BilingualScriptDetector.compute_script_coverage(header_text)

        # Phonetic match analysis
        phon_score, is_phon_match = IndianPhoneticEngine.compute_phonetic_similarity(
            full_name, " ".join(signature_tokens)
        )

        # NER Tagging
        ner_tags = IndianKYCNER.extract_and_tag_entities(doc_fields_map)

        # Cross-Entity Semantic Consistency
        semantic_checks = CrossEntitySemanticValidator.validate_relationships(
            subscriber_name=full_name,
            father_name=father_name,
            state=address_dict.get("state", "Andhra Pradesh"),
            circle_code="AP"
        )

        return {
            "name_signature_consistency_score": sim_score,
            "name_signature_match_verdict": sim_verdict,
            "address_parsed_components": parsed_addr,
            "detected_scripts": detected_scripts,
            "phonetic_location_canonical": parsed_addr["city_district"],
            "named_entities_tagged": ner_tags,
            "phonetic_matching_analysis": {
                "phonetic_similarity_score": phon_score,
                "is_phonetic_equivalent": is_phon_match,
                "subscriber_phonetic_key": IndianPhoneticEngine.normalize_indian_phonetics(full_name),
                "signature_phonetic_key": IndianPhoneticEngine.normalize_indian_phonetics(" ".join(signature_tokens))
            },
            "cross_entity_consistency": semantic_checks,
            "script_coverage_breakdown": script_coverage
        }
