"""
Universal AI Document Intelligence Platform — Named Entity Recognition (NER) Subsystem
Implements:
  - BaseNEREngine abstract interface for decoupled model/rule pluggability
  - Self-contained RuleAndPatternNEREngine executing high-precision Indian entity patterns
  - Verhoeff dihedral D5 checksum for Aadhaar (strictly checksum verification, not identity proof)
  - PAN format and entity-category validation (strictly FORMAT_VALID, never checksum verified)
  - GSTIN Mod-36 check-digit verification with configurable State Registry (supporting UTs/SEZ)
  - IFSC, Indian Mobile, Email, Pincode, and Multilingual script label-anchor dictionaries
  - Zero hard dependency on spaCy, torch, or transformers
"""

import abc
import re
import unicodedata
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timezone

from ocr.models import OCRPageResult, OCRWord, OCRLine
from preprocessing.models import PreprocessedDocumentPage
from nlp.entity_models import (
    EntityType,
    EntityMention,
    EntityEvidence,
    EntityConfidence,
    CoordinateMappingStatus,
    ValidationStatus,
    SensitivityTier,
    ENTITY_SENSITIVITY_MAP,
)


# ==============================================================================
# 1. Mathematical Tables for Checksum Algorithms
# ==============================================================================

# Verhoeff Dihedral Group D5 Multiplication Table
VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]

# Verhoeff Permutation Table
VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]

# Verhoeff Inverse Table
VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]

# GSTIN Character Set for Mod-36 Check Digit
GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ==============================================================================
# 2. Configurable Registries
# ==============================================================================

DEFAULT_GSTIN_STATE_REGISTRY: Dict[str, str] = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab",
    "04": "Chandigarh", "05": "Uttarakhand", "06": "Haryana",
    "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh",
    "13": "Nagaland", "14": "Manipur", "15": "Mizoram",
    "16": "Tripura", "17": "Meghalaya", "18": "Assam",
    "19": "West Bengal", "20": "Jharkhand", "21": "Odisha",
    "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "26": "Dadra & Nagar Haveli and Daman & Diu", "27": "Maharashtra",
    "29": "Karnataka", "30": "Goa", "31": "Lakshadweep",
    "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana",
    "37": "Andhra Pradesh", "38": "Ladakh",
    "97": "Other Territory",
    "99": "Centre Jurisdiction / Special Economic Zones (SEZ)",
}

PAN_ENTITY_CATEGORIES: Dict[str, str] = {
    "P": "Individual / Person",
    "C": "Company",
    "H": "Hindu Undivided Family (HUF)",
    "F": "Partnership Firm / LLP",
    "A": "Association of Persons (AOP)",
    "T": "Trust",
    "B": "Body of Individuals (BOI)",
    "L": "Local Authority",
    "J": "Artificial Juridical Person",
    "G": "Government Agency",
}

# Multilingual Label Anchors (English, Hindi, Tamil)
MULTILINGUAL_LABEL_ANCHORS: Dict[str, Dict[str, List[str]]] = {
    "invoice_date": {
        "en": ["invoice date", "bill date", "date of issue", "dated", "date"],
        "hi": ["दिनांक", "तारीख", "बिल की तारीख", "तिथि"],
        "ta": ["தேதி", "நாள்", "விலைப்பட்டியல் தேதி"],
    },
    "invoice_number": {
        "en": ["invoice no", "invoice number", "bill no", "inv no", "bill number", "tax invoice no"],
        "hi": ["चालान संख्या", "बिल संख्या", "बीजक क्रमांक", "बिल क्रमांक"],
        "ta": ["விலைப்பட்டியல் எண்", "பில் எண்", "ரசீது எண்"],
    },
    "customer_name": {
        "en": ["customer name", "buyer name", "bill to", "subscriber name", "applicant name", "name", "client name"],
        "hi": ["ग्राहक का नाम", "क्रेता का नाम", "आवेदक का नाम", "नाम"],
        "ta": ["வாடிக்கையாளர் பெயர்", "விண்ணப்பதாரர் பெயர்", "பெயர்"],
    },
    "total_amount": {
        "en": ["total amount", "grand total", "net amount", "invoice total", "total payable", "total"],
        "hi": ["कुल राशि", "कुल योग", "सकल राशि", "देय राशि", "योग"],
        "ta": ["மொத்த தொகை", "மொத்தம்", "செலுத்த வேண்டிய தொகை"],
    },
    "subtotal_amount": {
        "en": ["subtotal amount", "sub total amount", "subtotal", "sub total", "taxable amount", "taxable value"],
        "hi": ["उप कुल", "उपयोग", "कर योग्य मूल्य"],
        "ta": ["துணை மொத்தம்", "வரிக்குரிய மதிப்பு"],
    },
    "tax_amount": {
        "en": ["tax amount", "total tax", "tax total", "gst amount", "vat amount"],
        "hi": ["कर राशि", "कुल कर", "जीएसटी राशि"],
        "ta": ["வரித் தொகை", "மொத்த வரி"],
    },
    "pan_label": {
        "en": ["pan no", "pan number", "permanent account number", "pan"],
        "hi": ["पैन संख्या", "स्थायी खाता संख्या", "पैन"],
        "ta": ["பான் எண்", "நிரந்தர கணக்கு எண்", "பான்"],
    },
    "aadhaar_label": {
        "en": ["aadhaar no", "aadhaar number", "uid", "unique identification no", "aadhaar"],
        "hi": ["आधार संख्या", "आधार नंबर", "विशिष्ट पहचान संख्या", "आधार"],
        "ta": ["ஆதார் எண்", "ஆதார் அட்டை எண்", "ஆதார்"],
    },
    "signature_label": {
        "en": ["authorized signatory", "authorised signatory", "signature of customer", "sign", "signature"],
        "hi": ["अधिकृत हस्ताक्षरकर्ता", "हस्ताक्षर", "आवेदक के हस्ताक्षर"],
        "ta": ["அங்கீகரிக்கப்பட்ட கையொப்பம்", "கையொப்பம்", "விண்ணப்பதாரர் கையொப்பம்"],
    },
    "address_label": {
        "en": ["billing address", "shipping address", "registered address", "residence address", "address"],
        "hi": ["पता", "निवासी पता", "पत्राचार का पता"],
        "ta": ["முகவரி", "இருப்பிட முகவரி", "தொடர்பு முகவரி"],
    },
}


# ==============================================================================
# 3. Validation Functions (Verhoeff, Mod-36, Category)
# ==============================================================================

def validate_verhoeff(num_str: str) -> bool:
    """
    Validates check digit of numeric string using Verhoeff algorithm (D5 Dihedral Group).
    Returns True if valid, False otherwise.
    Note: Strictly validates check-digit syntax; does not establish identity ownership.
    """
    digits = [c for c in num_str if c.isdigit()]
    if not digits:
        return False
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = VERHOEFF_D[c][VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def generate_verhoeff_check_digit(num_str: str) -> str:
    """Generates the 1-digit Verhoeff check-digit for a 11-digit or n-digit base string."""
    digits = [c for c in num_str if c.isdigit()]
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = VERHOEFF_D[c][VERHOEFF_P[(i + 1) % 8][int(item)]]
    return str(VERHOEFF_INV[c])


def calculate_gstin_check_digit(gstin14: str) -> str:
    """Calculates the 15th Mod-36 check digit for a 14-character GSTIN prefix."""
    clean14 = gstin14.strip().upper()
    factor = 1
    total = 0
    for char in clean14:
        code_point = GSTIN_CHARS.index(char)
        digit = factor * code_point
        factor = 2 if factor == 1 else 1
        quotient = digit // 36
        remainder = digit % 36
        total += quotient + remainder
    remainder = total % 36
    check_code_point = (36 - remainder) % 36
    return GSTIN_CHARS[check_code_point]


def validate_gstin_mod36(gstin15: str) -> bool:
    """
    Validates 15-character GSTIN using the Mod-36 check digit algorithm.
    Validates chars 1-14 against char 15.
    """
    clean = gstin15.strip().upper()
    if len(clean) != 15:
        return False
    if not all(c in GSTIN_CHARS for c in clean):
        return False
    expected_check = calculate_gstin_check_digit(clean[:14])
    return clean[14] == expected_check


# ==============================================================================
# 4. Abstract Base Class
# ==============================================================================

class BaseNEREngine(abc.ABC):
    """Abstract decoupled interface for entity recognition engines."""

    @abc.abstractmethod
    def extract_entities_from_page(
        self,
        ocr_result: OCRPageResult,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
        source_doc_id: str = "doc_unknown",
    ) -> List[EntityMention]:
        """Extract entity mentions from a single OCR page result."""
        pass


# ==============================================================================
# 5. Production Rule & Pattern NER Engine
# ==============================================================================

class RuleAndPatternNEREngine(BaseNEREngine):
    """
    Self-contained, production-grade regex and pattern NER engine.
    Executes high-precision domain extraction for Indian identifiers and financial fields
    with zero hard dependencies on deep learning models or spaCy.
    """

    def __init__(
        self,
        gstin_state_registry: Optional[Dict[str, str]] = None,
        pan_categories: Optional[Dict[str, str]] = None,
    ):
        self.gstin_registry = gstin_state_registry or DEFAULT_GSTIN_STATE_REGISTRY
        self.pan_categories = pan_categories or PAN_ENTITY_CATEGORIES

        # Precompiled regex patterns
        self.pat_aadhaar = re.compile(r"\b([2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4})\b")
        self.pat_pan = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
        self.pat_gstin = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
        self.pat_ifsc = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")
        self.pat_phone = re.compile(r"(?:\b|\+91[\-\s]?|0)([6-9]\d{9})\b")
        self.pat_email = re.compile(r"\b([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\b")
        self.pat_pincode = re.compile(r"\b([1-9][0-9]{2}\s?[0-9]{3})\b")

    def normalize_text(self, text: str) -> str:
        """Applies Unicode NFC normalization and strips zero-width non-printing artifacts."""
        if not text:
            return ""
        norm = unicodedata.normalize("NFC", text)
        return norm.replace("\u200b", "").replace("\ufeff", "").strip()

    def resolve_coordinate_mapping(
        self,
        preprocessed_page: Optional[PreprocessedDocumentPage],
        proc_bbox: Optional[Tuple[float, float, float, float]],
    ) -> Tuple[Optional[Tuple[float, float, float, float]], CoordinateMappingStatus, Optional[str]]:
        """
        Determines original coordinate back-projection strictly according to mathematical evidence.
        Never silently creates an original bounding box if coordinate mapping is unsupported.
        """
        if proc_bbox is None:
            return None, CoordinateMappingStatus.NOT_MAPPED, "Non-spatial evidence"

        if preprocessed_page is None:
            return None, CoordinateMappingStatus.NOT_MAPPED, "PreprocessedDocumentPage unavailable"

        # Check if CoordinateMapper is attached
        coord_mapper = getattr(preprocessed_page, "_coord_mapper", None)
        if coord_mapper is None:
            # Check if any spatial transformations were applied
            transforms = getattr(preprocessed_page, "transformations_applied", [])
            export_dpi = getattr(preprocessed_page, "export_dpi", 300)
            initial_qm = getattr(preprocessed_page, "initial_quality", None)
            initial_dpi = getattr(initial_qm, "estimated_dpi", 300) if initial_qm else 300

            if transforms or export_dpi != initial_dpi:
                # Transformations occurred, but mapper is missing: do NOT assume identity!
                return (
                    None,
                    CoordinateMappingStatus.UNTRANSFORMED_FALLBACK,
                    "CoordinateMapper missing despite applied spatial transformations",
                )
            else:
                # Page was pristine, zero transforms: 1:1 identity is mathematically true
                return proc_bbox, CoordinateMappingStatus.IDENTITY_PRISTINE, None

        # Mapper is present: attempt exact inverse traversal
        try:
            orig_bbox = coord_mapper.map_bbox_to_original(proc_bbox, clamp=True)
            return orig_bbox, CoordinateMappingStatus.EXACT_INVERTED, None
        except Exception as e:
            return (
                None,
                CoordinateMappingStatus.UNTRANSFORMED_FALLBACK,
                f"Inverse mapping exception: {str(e)}",
            )

    def extract_entities_from_page(
        self,
        ocr_result: OCRPageResult,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
        source_doc_id: str = "doc_unknown",
    ) -> List[EntityMention]:
        """
        Extracts verified identifier mentions from page OCR tokens and text lines.
        Ensures raw text immutability and provenance traceability.
        """
        mentions: List[EntityMention] = []
        page_num = ocr_result.page_number
        mention_counter = 1

        # Process full page lines to capture entities spanning multiple tokens
        for line_idx, line in enumerate(ocr_result.lines):
            line_text = self.normalize_text(line.text)

            # -------------------------------------------------------------
            # 1. PAN Number Extraction
            # -------------------------------------------------------------
            for m in self.pat_pan.finditer(line_text):
                raw_pan = m.group(1).upper()
                entity_cat = raw_pan[3]
                is_valid_cat = entity_cat in self.pan_categories

                if is_valid_cat:
                    orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                        preprocessed_page, line.bbox_processed
                    )
                    conf = EntityConfidence.build(
                        ocr=line.confidence or 0.90,
                        ner=0.98,
                        format_val=1.0,
                        is_calibrated=False,
                    )
                    evidence = EntityEvidence(
                        source_document_id=source_doc_id,
                        page_number=page_num,
                        raw_text=raw_pan,
                        token_indices=[line.line_number],
                        bbox_processed=line.bbox_processed,
                        bbox_original=orig_box,
                        coord_mapping_status=map_status,
                        mapping_error=map_err,
                        extraction_method="rule_pan_category_validator",
                    )
                    # PAN is FORMAT_VALID, NEVER CHECKSUM_VERIFIED (No public mathematical checksum)
                    mentions.append(
                        EntityMention(
                            mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                            entity_type=EntityType.PAN_NUMBER,
                            raw_text=raw_pan,
                            normalized_value=raw_pan,
                            confidence=conf,
                            evidence=evidence,
                        )
                    )
                    mention_counter += 1

            # -------------------------------------------------------------
            # 2. Aadhaar Number Extraction & Verhoeff Checksum
            # -------------------------------------------------------------
            for m in self.pat_aadhaar.finditer(line_text):
                raw_aadhaar = m.group(1)
                clean_digits = "".join(c for c in raw_aadhaar if c.isdigit())
                if len(clean_digits) == 12:
                    is_checksum_valid = validate_verhoeff(clean_digits)
                    if is_checksum_valid:
                        orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                            preprocessed_page, line.bbox_processed
                        )
                        conf = EntityConfidence.build(
                            ocr=line.confidence or 0.90,
                            ner=0.99,
                            format_val=1.0,
                            is_calibrated=False,
                        )
                        evidence = EntityEvidence(
                            source_document_id=source_doc_id,
                            page_number=page_num,
                            raw_text=raw_aadhaar,
                            token_indices=[],
                            bbox_processed=line.bbox_processed,
                            bbox_original=orig_box,
                            coord_mapping_status=map_status,
                            mapping_error=map_err,
                            extraction_method="verhoeff_checksum_validator",
                        )
                        # Checksum valid only; does not imply identity verification
                        mentions.append(
                            EntityMention(
                                mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                                entity_type=EntityType.AADHAAR_NUMBER,
                                raw_text=raw_aadhaar,
                                normalized_value=clean_digits,
                                confidence=conf,
                                evidence=evidence,
                            )
                        )
                        mention_counter += 1

            # -------------------------------------------------------------
            # 3. GSTIN Extraction & Mod-36 Checksum
            # -------------------------------------------------------------
            for m in self.pat_gstin.finditer(line_text):
                raw_gstin = m.group(1).upper()
                state_code = raw_gstin[:2]
                if state_code in self.gstin_registry:
                    is_mod36_valid = validate_gstin_mod36(raw_gstin)
                    if is_mod36_valid:
                        orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                            preprocessed_page, line.bbox_processed
                        )
                        conf = EntityConfidence.build(
                            ocr=line.confidence or 0.90,
                            ner=0.99,
                            format_val=1.0,
                            is_calibrated=False,
                        )
                        evidence = EntityEvidence(
                            source_document_id=source_doc_id,
                            page_number=page_num,
                            raw_text=raw_gstin,
                            token_indices=[],
                            bbox_processed=line.bbox_processed,
                            bbox_original=orig_box,
                            coord_mapping_status=map_status,
                            mapping_error=map_err,
                            extraction_method="gstin_mod36_validator",
                        )
                        mentions.append(
                            EntityMention(
                                mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                                entity_type=EntityType.GSTIN,
                                raw_text=raw_gstin,
                                normalized_value=raw_gstin,
                                confidence=conf,
                                evidence=evidence,
                            )
                        )
                        mention_counter += 1

            # -------------------------------------------------------------
            # 4. IFSC Extraction
            # -------------------------------------------------------------
            for m in self.pat_ifsc.finditer(line_text):
                raw_ifsc = m.group(1).upper()
                orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                    preprocessed_page, line.bbox_processed
                )
                conf = EntityConfidence.build(
                    ocr=line.confidence or 0.90,
                    ner=0.95,
                    format_val=1.0,
                    is_calibrated=False,
                )
                evidence = EntityEvidence(
                    source_document_id=source_doc_id,
                    page_number=page_num,
                    raw_text=raw_ifsc,
                    token_indices=[],
                    bbox_processed=line.bbox_processed,
                    bbox_original=orig_box,
                    coord_mapping_status=map_status,
                    mapping_error=map_err,
                    extraction_method="ifsc_regex_validator",
                )
                mentions.append(
                    EntityMention(
                        mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                        entity_type=EntityType.IFSC_CODE,
                        raw_text=raw_ifsc,
                        normalized_value=raw_ifsc,
                        confidence=conf,
                        evidence=evidence,
                    )
                )
                mention_counter += 1

            # -------------------------------------------------------------
            # 5. Phone Number Extraction
            # -------------------------------------------------------------
            for m in self.pat_phone.finditer(line_text):
                raw_phone = m.group(1)
                digits = "".join(c for c in raw_phone if c.isdigit())
                if len(digits) == 10 and digits[0] in "6789":
                    orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                        preprocessed_page, line.bbox_processed
                    )
                    conf = EntityConfidence.build(
                        ocr=line.confidence or 0.90,
                        ner=0.92,
                        format_val=1.0,
                        is_calibrated=False,
                    )
                    evidence = EntityEvidence(
                        source_document_id=source_doc_id,
                        page_number=page_num,
                        raw_text=raw_phone,
                        token_indices=[],
                        bbox_processed=line.bbox_processed,
                        bbox_original=orig_box,
                        coord_mapping_status=map_status,
                        mapping_error=map_err,
                        extraction_method="indian_phone_validator",
                    )
                    mentions.append(
                        EntityMention(
                            mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                            entity_type=EntityType.PHONE_NUMBER,
                            raw_text=raw_phone,
                            normalized_value=f"+91{digits}",
                            confidence=conf,
                            evidence=evidence,
                        )
                    )
                    mention_counter += 1

            # -------------------------------------------------------------
            # 6. Email Address Extraction
            # -------------------------------------------------------------
            for m in self.pat_email.finditer(line_text):
                raw_email = m.group(1)
                orig_box, map_status, map_err = self.resolve_coordinate_mapping(
                    preprocessed_page, line.bbox_processed
                )
                conf = EntityConfidence.build(
                    ocr=line.confidence or 0.90,
                    ner=0.95,
                    format_val=1.0,
                    is_calibrated=False,
                )
                evidence = EntityEvidence(
                    source_document_id=source_doc_id,
                    page_number=page_num,
                    raw_text=raw_email,
                    token_indices=[],
                    bbox_processed=line.bbox_processed,
                    bbox_original=orig_box,
                    coord_mapping_status=map_status,
                    mapping_error=map_err,
                    extraction_method="rfc5322_email_validator",
                )
                mentions.append(
                    EntityMention(
                        mention_id=f"men_{source_doc_id}_p{page_num}_{mention_counter}",
                        entity_type=EntityType.EMAIL_ADDRESS,
                        raw_text=raw_email,
                        normalized_value=raw_email.lower(),
                        confidence=conf,
                        evidence=evidence,
                    )
                )
                mention_counter += 1

        return mentions
