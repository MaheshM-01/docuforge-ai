"""
DocuForge AI — Universal Evidence-Based Customer Name Extraction & Validation Engine
===================================================================================
Extracts, preserves, validates, and reconciles customer/applicant names across
heterogeneous document templates without hardcoding names, reversing word order,
synthesizing missing components, or silently rewriting OCR text.

Validation Taxonomy:
  - VERIFIED:     Strong OCR & field-association evidence, zero material conflict.
  - NEEDS_REVIEW: Ambiguous/low-conf OCR, heuristic label, minor variation, or ambiguity.
  - MISMATCH:     Material conflict between authoritative source evidence or failed invariant.
  - NOT_FOUND:    No valid customer-name field identified in the document.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field


# ==============================================================================
# 1. Structured Domain Models (Phase 3 API Contract)
# ==============================================================================

class NameValidationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    MISMATCH = "MISMATCH"
    NOT_FOUND = "NOT_FOUND"


class NameSourceProvenance(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: Optional[int] = None
    bounding_box: Optional[Dict[str, float]] = None
    ocr_text: Optional[str] = None
    field_label: Optional[str] = None
    extraction_method: Optional[str] = None
    ocr_confidence: float = 0.0
    label_bounding_box: Optional[Dict[str, float]] = None
    neighboring_text: List[str] = Field(default_factory=list)


class NameCandidate(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    original_value: str
    normalized_value: str
    ocr_confidence: float = 0.0
    association_confidence: float = 0.0
    validation_confidence: float = 0.0
    source_role: str = "labeled_kv"
    document_source: str = "single_document"
    source: NameSourceProvenance = Field(default_factory=NameSourceProvenance)
    first_name: Optional[str] = None
    middle_name: Optional[str] = None
    last_name: Optional[str] = None
    processing_history: List[str] = Field(default_factory=list)
    rejected: bool = False
    rejection_reasons: List[str] = Field(default_factory=list)
    confidence_provenance: Dict[str, Any] = Field(default_factory=dict)


class CustomerNameExtractionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    original_value: Optional[str] = None
    normalized_value: Optional[str] = None
    first_name: Optional[str] = None
    middle_name: Optional[str] = None
    last_name: Optional[str] = None
    full_name: Optional[str] = None
    confidence: float = 0.0
    ocr_confidence: float = 0.0
    association_confidence: float = 0.0
    validation_confidence: float = 0.0
    validation_status: NameValidationStatus = NameValidationStatus.NOT_FOUND
    validation_errors: List[str] = Field(default_factory=list)
    source: NameSourceProvenance = Field(default_factory=NameSourceProvenance)
    candidates: List[NameCandidate] = Field(default_factory=list)
    rejected_candidates: List[NameCandidate] = Field(default_factory=list)
    cross_document_comparison: Dict[str, Any] = Field(default_factory=dict)
    script_summary: List[str] = Field(default_factory=list)
    needs_human_review: bool = False
    normalization_notes: List[str] = Field(default_factory=list)

    def to_compact_dict(self) -> Dict[str, Any]:
        """Serializes primary structured customer_name payload cleanly."""
        norm_tokens = _tokenize_name_for_compare(self.normalized_value, split_hyphens=True) if self.normalized_value else []
        review_reasons = (
            list(self.validation_errors)
            if (self.needs_human_review or self.validation_status == NameValidationStatus.NOT_FOUND)
            else []
        )
        return {
            "original_value": self.original_value,
            "normalized_value": self.normalized_value,
            "normalized_comparison_tokens": norm_tokens,
            "first_name": self.first_name,
            "middle_name": self.middle_name,
            "last_name": self.last_name,
            "full_name": self.full_name,
            "confidence": round(self.confidence, 4),
            "ocr_confidence": round(self.ocr_confidence, 4),
            "association_confidence": round(self.association_confidence, 4),
            "validation_confidence": round(self.validation_confidence, 4),
            "validation_status": self.validation_status.value,
            "validation_errors": list(self.validation_errors),
            "manual_review_reasons": review_reasons,
            "source": {
                "page_number": self.source.page_number,
                "bounding_box": self.source.bounding_box,
                "label_bounding_box": self.source.label_bounding_box,
                "ocr_text": self.source.ocr_text,
                "field_label": self.source.field_label,
                "extraction_method": self.source.extraction_method,
                "ocr_confidence": round(float(self.source.ocr_confidence), 4),
            },
            "candidates": [c.model_dump() for c in self.candidates],
            "rejected_candidates": [c.model_dump() for c in self.rejected_candidates],
            "cross_document_comparison": dict(self.cross_document_comparison),
            "script_summary": list(self.script_summary),
            "needs_human_review": self.needs_human_review,
            "normalization_notes": list(self.normalization_notes),
        }


# ==============================================================================
# 2. Evidence-Driven Rules & Taxonomies (No Document-Specific Name Hardcoding)
# ==============================================================================

CUSTOMER_NAME_LABELS_EXACT: Dict[str, float] = {
    "customer name": 0.95,
    "customer's name": 0.96,
    "customers name": 0.95,
    "custontr's nume": 0.95,
    "custontr's name": 0.95,
    "customer's nume": 0.95,
    "name of customer": 0.95,
    "name of the customer": 0.95,
    "applicant name": 0.95,
    "applicant's name": 0.95,
    "name of applicant": 0.95,
    "name of the applicant": 0.95,
    "applicant legal name": 0.95,
    "applicant full name": 0.95,
    "subscriber name": 0.95,
    "subscriber's name": 0.95,
    "elector's name": 0.95,
    "electors name": 0.95,
    "cardholder name": 0.93,
    "account holder name": 0.93,
    "policyholder name": 0.93,
    "full name": 0.92,
    "legal name": 0.92,
    "candidate name": 0.90,
    "client name": 0.88,
    "buyer name": 0.86,
    "name": 0.82,
}

COMPONENT_LABELS: Dict[str, str] = {
    "first name": "first_name",
    "given name": "first_name",
    "given names": "first_name",
    "middle name": "middle_name",
    "last name": "last_name",
    "surname": "last_name",
    "family name": "last_name",
}

RELATION_OR_NON_CUSTOMER_LABEL_TERMS: Tuple[str, ...] = (
    "father", "fether", "fatther", "fnther", "fathcr", "fathor", "fauher",
    "mother", "mothor", "mouhbr", "husband", "hubsand", "hugband", "llushand", "lushand", "hushand", "lusband",
    "spouse", "wife", "guardian", "parent", "son of", "daughter of", "wife of",
    "s/o", "d/o", "w/o", "c/o", "care of", "relative",
    "retailer", "distributor", "dealer", "channel partner", "operator", "ope.name", "ope name",
    "operstor", "operater", "opertor", "oprator", "existing operator", "eisting operstor",
    "agent", "employee", "staff", "authorized signatory", "authorised signatory",
    "authorized person", "authorised person", "signatory", "witness",
    "nominee", "local reference", "referee", "calling party", "callinophrty", "callino", "declarant",
    "company name", "entity name", "firm name",
    "full name and address", "full name & address", "name and address of",
    "organization", "organisation", "employer", "bank name", "branch",
    "plan name", "tariff", "product", "registered", "seller", "vendor",
    "supplier", "issuing authority", "signature of", "declaration",
    "connections held", "held in the name", "operator-wise", "usage of",
    "status of subscriber", "profession of subscriber", "occupation of subscriber",
    "subscriber to bharti", "in my presence",
)

_NON_CUSTOMER_LABEL_RE = re.compile(
    r"\b(?:f[ae]th[eo]?r\w*|fnth\w*|fauher\w*|m[eo]th[eo]?r\w*|mouh\w*|"
    r"h[uv]?[sg]?[bh][ae]?nd\w*|h[uv]bs[ae]?nd\w*|ll?ush\w*|sp[eo]use|w[i1]fe|gu[ae]rd\w*|nom[i1]nee|"
    r"r[eo]t[ae][i1]l\w*|d[ei][ae]l[eo]r\w*|d[i1]strib\w*|"
    r"[eo]p[eo]r[sa]?t[eo]r|ope\.?\s*name|emp[l1]oy\w*|sign[ae]t\w*|w[i1]tn[eo]ss|"
    r"callin[og]\w*|decl[ae]r\w*|ref[eo]r[eo]e)\b",
    re.IGNORECASE,
)

TEMPLATE_NOISE_EXACT: Set[str] = {
    "name", "customer", "applicant", "subscriber", "full name", "first name",
    "middle name", "last name", "surname", "given name", "given names",
    "customer name", "customer's name", "applicant name", "subscriber name",
    "father", "father name", "father's name", "mother name", "husband name",
    "male", "female", "transgender", "gender", "sex", "dob", "date of birth",
    "nationality", "indian", "signature", "date", "place", "address", "pin",
    "pin code", "pincode", "mobile", "phone", "email", "e-mail", "e-maa",
    "e-mail id", "e-maa id", "email id", "yes", "no", "na", "n/a", "nil",
    "none", "null", "bharti airtel", "bharti airtel limited", "airtel",
    "airtel money", "existing operator name", "eisting operstor name",
    "existing product", "product", "local reference", "mnp port-in details",
    "government of india", "unique identification authority of india",
    "income tax department", "election commission of india", "republic of india",
    "household card", "family details",
    "customer relationship form", "customer acquisition form", "application form",
    "postpaid customer relationship form", "prepaid customer acquisition form",
    "declaration by customer", "declaration of pos", "for office use",
    "for office use only", "to be filled in block letters", "mandatory",
    "optional", "local", "individual", "prepaid", "postpaid", "salaried",
    "self attested", "specimen", "verified", "wise)", "operator-wise",
    "aadhaar", "aadhaar card", "uid card", "pan", "pan card", "passport",
    "voter id", "as given in poi", "as given in poi attached",
    "as given in poi/poa", "as given in supporting poa document",
    "documents submitted", "document submitted",
    "not_extracted", "not_detected", "subscriber",
}

TEMPLATE_NOISE_COMPACT: Set[str] = {
    re.sub(r"[^a-z]", "", item.lower()) for item in TEMPLATE_NOISE_EXACT if re.sub(r"[^a-z]", "", item.lower())
} | {
    "firstname", "middlename", "lastname", "fullname", "surname", "givenname", "givennames",
    "customername", "customersname", "applicantname", "subscribername",
    "fathername", "fathersname", "husbandname", "husbandsname", "mothername", "mothersname",
    "electorname", "electorsname", "airtelmoney", "existingoperator", "existingoperatorname",
    "eistingoperstorname", "existingproduct", "edstingproduct", "localreference",
    "mnpportindetails", "householdcard", "familydetails",
    "andaddressoftheapplicant", "addressoftheapplicant", "fullnameandaddressoftheapplicant",
    "addressofthedeclarant", "fullnameandaddressofthedeclarant",
    "amountoftransaction", "particularsoftransaction", "detailsofdocuments",
    "governmentofindia", "govemmentofindia", "govemmentofihidia", "govermmentofinidia",
    "govermmentofindia", "electioncommissionofindia", "electioncommissionoﬁndia",
    "pleasetellus", "pleasetellusab", "tobefilledinblockletters",
}

KNOWN_PLACE_OR_DOC_NOISE: Tuple[str, ...] = (
    "government of india", "govemment of india", "govermment of india",
    "govemment of ihidia", "govermment of inidia",
    "unique identification", "income tax department",
    "election commission", "permanent account", "relationship form",
    "acquisition form", "application form", "customer type", "segment",
    "declaration", "terms & conditions", "terms and conditions",
    "proof of identity", "proof of address", "enrollment", "enrolment",
    "your aadhaar", "date of birth", "year of birth", "mobile number",
    "household card", "family details", "mnp port-in", "airtel money",
    "particulars of transaction", "amount of transaction",
    "address of applicant", "address of the declarant", "source of income",
)

POI_POINTER_REGEX = re.compile(
    r"(?:\bpoi\b|\bpoa\b|p[o0][il1a]\b|attached).*?(?:as\s*given|as\s*per|attached|same\s*as|support)|"
    r"(?:as\s*given|as\s*per|given\s+in|same\s*as).*?(?:p[o0][il1a]|attach|proof|support)|"
    r"(?:asgiven|givenin|asper).{0,16}(?:poi|poa|pol|attach|proof)",
    re.IGNORECASE,
)

_FORM_PROMPT_PREFIX_RE = re.compile(
    r"^\s*(?:and|or|of|the|for|in|to|as|by|with|if)\b.*?\b"
    r"(?:address|applicant|customer|subscriber|declarant|transaction|document|details|"
    r"pin|proof|identity|signature|date|declaration)\b",
    re.IGNORECASE,
)

_OCR_GOV_INDIA_RE = re.compile(
    r"\bgov[eo]r[mn]{1,3}[eo]nt\s+of\s+[il1]n[di]{1,3}[ao]\b",
    re.IGNORECASE,
)

_NON_CUSTOMER_SECTION_BANNER_RE = re.compile(
    r"\b(?:local\s*reference|referee|calling\s*party|mnp\s*port|"
    r"declaration\s*of\s*(?:pos|retailer|distributor|channel|airtel\s*employee)|"
    r"(?:distributor|pos|retailer)\s*declaration|"
    r"channel\s*partner|employee\s*activating|form\s*60|form\s*61|family\s*details|"
    r"documents?\s*submitted)\b",
    re.IGNORECASE,
)
_CUSTOMER_SECTION_RESET_RE = re.compile(
    r"\b(?:customer\s*details|subscriber\s*details|applicant\s*details|"
    r"personal\s*details|kyc\s*details)\b",
    re.IGNORECASE,
)
_POS_FOOTER_CONTEXT_RE = re.compile(
    r"\b(?:stamp|pos\s*code|distributor\s*code|dealer\s*code|"
    r"agent\s*code|retailer\s*code|employee\s*code|fos\s*code)\b",
    re.IGNORECASE,
)

RELATION_VALUE_PREFIX_RE = re.compile(
    r"^\s*(?:father(?:'s)?|mother(?:'s)?|husband(?:'s)?|spouse(?:'s)?|guardian(?:'s)?|"
    r"s\s*[/\\]\s*o|d\s*[/\\]\s*o|w\s*[/\\]\s*o|c\s*[/\\]\s*o|"
    r"(?:retailer|agent|dealer|operator|employee|authorized)\s+name)\b",
    re.IGNORECASE,
)

# Permissive Unicode letter check + allowed name punctuation:
# spaces, hyphen '-', apostrophe "'" / "’", period '.', comma ',' only inside initials/titles
_ALLOWED_NAME_PUNCT = set(" -'’.,")


# ==============================================================================
# 3. Helper Utilities (Script Detection, Geometry, Conservative Normalization)
# ==============================================================================

def _is_alpha_char(ch: str) -> bool:
    """True for Unicode letters and combining marks (accents, Indic matras/virama)."""
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "M")


def detect_scripts_in_text(text: str) -> List[str]:
    scripts: List[str] = []
    has_latin = any(
        unicodedata.category(c).startswith("L")
        and ("a" <= c.lower() <= "z" or unicodedata.name(c, "").startswith("LATIN"))
        for c in text
    )
    has_devanagari = any(0x0900 <= ord(c) <= 0x097F for c in text)
    has_telugu = any(0x0C00 <= ord(c) <= 0x0C7F for c in text)
    has_tamil = any(0x0B80 <= ord(c) <= 0x0BFF for c in text)
    has_other = any(
        unicodedata.category(c).startswith("L")
        and not ("a" <= c.lower() <= "z" or unicodedata.name(c, "").startswith("LATIN"))
        and not (0x0900 <= ord(c) <= 0x097F)
        and not (0x0C00 <= ord(c) <= 0x0C7F)
        and not (0x0B80 <= ord(c) <= 0x0BFF)
        for c in text
    )
    if has_latin:
        scripts.append("Latin")
    if has_devanagari:
        scripts.append("Devanagari")
    if has_telugu:
        scripts.append("Telugu")
    if has_tamil:
        scripts.append("Tamil")
    if has_other:
        scripts.append("OtherUnicodeScript")
    return scripts


def _is_poi_pointer_phrase(text: str) -> bool:
    if not text:
        return False
    if POI_POINTER_REGEX.search(text):
        return True
    compact = re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFC", text).lower())
    if not compact:
        return False
    if any(k in compact for k in ("poiattached", "poaattached", "polattached", "inpoiattached", "inpoaattached", "inpolattached")):
        return True
    if ("asgiven" in compact or "givenin" in compact or "asper" in compact or "sameas" in compact or "supporting" in compact):
        if any(k in compact for k in ("poi", "poa", "pol", "attach", "proof", "poadoc", "poidoc")):
            return True
    return False


def preserve_and_clean_name(raw: Optional[str], *, allow_single_initial: bool = False) -> Tuple[Optional[str], List[str]]:
    """
    Conservatively trims surrounding delimiters and collapses extra whitespace
    while strictly preserving:
      - Original spelling & character sequence
      - Original word order
      - Single-letter initials (when allow_single_initial=True, e.g. explicit 'First Name: K')
      - Hyphens ('Jean-Luc'), apostrophes ("O'Connor", "D'Souza")
      - Valid non-Latin scripts (Devanagari, Telugu, etc.)
    Rejects POI/POA instruction pointers, form headings/prompts, placeholders,
    isolated 1-letter fragments, and OCR-garbled statutory headers.
    """
    notes: List[str] = []
    if raw is None:
        return None, ["empty_input"]

    text = str(raw).replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return None, ["empty_input"]

    if RELATION_VALUE_PREFIX_RE.search(text):
        return None, ["non_customer_relation_or_role_prefix"]

    if _is_poi_pointer_phrase(text):
        return None, ["contractual_poi_pointer"]

    # Trim outer delimiter punctuation only (never strip interior '-' / "'" / '.')
    trimmed = re.sub(r"^[\s:：\-–—|*,]+", "", text)
    trimmed = re.sub(r"[\s:：|*,;]+$", "", trimmed)
    trimmed = re.sub(r"\s{2,}", " ", trimmed).strip()

    if trimmed != str(raw).strip():
        notes.append("outer_delimiter_or_whitespace_trimmed")

    if not trimmed:
        return None, ["empty_after_trim"]

    if _is_poi_pointer_phrase(trimmed):
        return None, ["contractual_poi_pointer"]

    # Reject emails, URLs, phones, numeric codes, unmatched parentheses
    if "@" in trimmed or "www." in trimmed.lower() or "http" in trimmed.lower():
        return None, ["contact_or_url_rejected"]
    if trimmed.count("(") != trimmed.count(")") or trimmed.endswith(")") or trimmed.startswith("("):
        return None, ["parenthetical_fragment_rejected"]
    if re.search(r"\d", trimmed):
        return None, ["contains_digits"]

    lower_trimmed = trimmed.lower()
    if (
        any(t in lower_trimmed for t in KNOWN_PLACE_OR_DOC_NOISE)
        or _OCR_GOV_INDIA_RE.search(trimmed)
        or _FORM_PROMPT_PREFIX_RE.search(trimmed)
    ):
        return None, ["form_or_header_noise"]

    lower_norm = re.sub(r"\s+", " ", lower_trimmed).strip(" .")
    compact_alpha = re.sub(r"[^a-z]", "", lower_norm)
    if lower_norm in TEMPLATE_NOISE_EXACT or (compact_alpha and compact_alpha in TEMPLATE_NOISE_COMPACT):
        return None, ["template_stopword"]

    # Ensure acceptable alphabetic Unicode content; standalone 1-letter fragments are never full names
    alpha_count = sum(1 for c in trimmed if _is_alpha_char(c))
    if alpha_count == 0:
        return None, ["no_alphabetic_characters"]
    if not allow_single_initial and alpha_count < 2:
        return None, ["single_character_fragment"]

    disallowed = [c for c in trimmed if not (_is_alpha_char(c) or c in _ALLOWED_NAME_PUNCT)]
    if disallowed:
        return None, [f"disallowed_characters:{''.join(sorted(set(disallowed)))}"]

    return trimmed, notes


def _extract_bbox_dict(line: Any) -> Optional[Dict[str, float]]:
    if line is None:
        return None
    bx = getattr(line, "bbox_processed", getattr(line, "bbox", None))
    if bx is None and isinstance(line, dict):
        bx = line.get("bbox_processed") or line.get("bbox")
    if bx is None:
        return None
    if hasattr(bx, "x1"):
        return {"x1": float(bx.x1), "y1": float(bx.y1), "x2": float(bx.x2), "y2": float(bx.y2)}
    if isinstance(bx, dict) and "x1" in bx and "y1" in bx:
        return {
            "x1": float(bx["x1"]),
            "y1": float(bx["y1"]),
            "x2": float(bx.get("x2", float(bx["x1"]) + float(bx.get("w", 10.0)))),
            "y2": float(bx.get("y2", float(bx["y1"]) + float(bx.get("h", 10.0)))),
        }
    if isinstance(bx, (list, tuple)) and len(bx) == 4:
        x, y, c3, c4 = [float(v) for v in bx]
        if c3 > x and c4 > y:
            return {"x1": x, "y1": y, "x2": c3, "y2": c4}
        return {"x1": x, "y1": y, "x2": x + c3, "y2": y + c4}
    return None


def _norm_label(label: Optional[str]) -> str:
    if not label:
        return ""
    s = re.sub(r"[*:：\-–—|]+", " ", str(label).lower())
    return re.sub(r"\s+", " ", s).strip()


def _is_non_customer_label(label: str) -> bool:
    lbl_l = _norm_label(label)
    if not lbl_l:
        return False
    if any(term in lbl_l for term in RELATION_OR_NON_CUSTOMER_LABEL_TERMS):
        return True
    lbl_compact = re.sub(r"\s+", "", lbl_l)
    if any(t in lbl_compact for t in ("hugbandsname", "husbandsname", "fathersname", "mothersname")):
        return True
    return bool(_NON_CUSTOMER_LABEL_RE.search(lbl_l))


def _match_customer_label(label: str) -> Tuple[Optional[str], float]:
    """
    Matches text against customer-name or explicit component labels.
    Returns (canonical_role_or_component, association_base_score).
    Rejects relative/retailer/company/declaration labels immediately.
    """
    lbl_clean = _norm_label(label)
    if not lbl_clean or _is_non_customer_label(lbl_clean):
        return None, 0.0

    # 1. Explicit component labels MUST be checked before bare 'name' so 'First Name' / 'Last Name'
    # are routed to labeled component assembly rather than misclassified as conflicting full names.
    for comp_key, comp_name in sorted(COMPONENT_LABELS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if lbl_clean == comp_key or re.search(rf"\b{re.escape(comp_key)}\b", lbl_clean):
            return comp_name, 0.90

    # 2. Exact customer-name label match
    for lbl_key, score in sorted(CUSTOMER_NAME_LABELS_EXACT.items(), key=lambda kv: len(kv[0]), reverse=True):
        if lbl_clean == lbl_key or re.search(rf"\b{re.escape(lbl_key)}\b", lbl_clean):
            if lbl_key == "name" and len(lbl_clean.split()) > 3:
                continue
            return "customer_name", score

    return None, 0.0


def _tokenize_name_for_compare(value: str, *, split_hyphens: bool = False, fold_latin_accents: bool = True) -> List[str]:
    """
    Splits a name into normalized comparison tokens while leaving original OCR values untouched.
    - Preserves Unicode non-Latin letters & Indic combining matras (never strips vowel signs).
    - Optionally folds combining diacritics on Latin letters only (e.g. José -> jose).
    - Removes apostrophes/periods cleanly without synthesizing missing words.
    """
    nfc = unicodedata.normalize("NFC", value.strip())
    sep_pat = r"[\s,\-–—/]+" if split_hyphens else r"[\s,/]+"
    raw_tokens = re.split(sep_pat, nfc)
    out: List[str] = []
    for t in raw_tokens:
        t_no_punct = re.sub(r"[.'’\-–—]", "", t)
        if fold_latin_accents:
            rebuilt: List[str] = []
            for ch in t_no_punct:
                cat = unicodedata.category(ch)
                if cat.startswith("L") and unicodedata.name(ch, "").startswith("LATIN"):
                    nfd = unicodedata.normalize("NFD", ch)
                    rebuilt.extend(c for c in nfd if unicodedata.category(c) != "Mn")
                else:
                    rebuilt.append(ch)
            t_no_punct = "".join(rebuilt)
        t_clean = unicodedata.normalize("NFC", t_no_punct).casefold()
        if t_clean:
            out.append(t_clean)
    return out


def _edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _is_minor_ocr_or_spelling_variation(tok_a: str, tok_b: str) -> bool:
    """
    Conservative check for genuine minor OCR/transliteration variance (e.g. Venkatesh vs Parameshwara).
    Blocks distinct roots sharing a surname (e.g. Ramesh vs Suresh, Kavitha vs Sunitha).
    """
    if tok_a == tok_b:
        return True
    if not tok_a or not tok_b:
        return False
    min_len = min(len(tok_a), len(tok_b))
    max_len = max(len(tok_a), len(tok_b))
    # Distinct first letters on short/medium tokens indicate distinct names, not minor typos
    if min_len <= 7 and tok_a[0] != tok_b[0]:
        return False
    ed = _edit_distance(tok_a, tok_b)
    allowed_ed = 1 if max_len <= 6 else 2
    return ed <= allowed_ed


def _align_tokens_exact_and_initials(toks_a: List[str], toks_b: List[str]) -> Tuple[int, int]:
    """
    Finds greedy 1-to-1 matching between two token lists.
    Returns (exact_matches, initial_matches).
    """
    used_b: Set[int] = set()
    exact_matches = 0
    initial_matches = 0

    # Pass 1: exact token matches
    unmatched_a: List[str] = []
    for a in toks_a:
        hit = next((j for j, b in enumerate(toks_b) if j not in used_b and a == b), -1)
        if hit >= 0:
            used_b.add(hit)
            exact_matches += 1
        else:
            unmatched_a.append(a)

    # Pass 2: single-character initial prefix matches against remaining tokens
    for a in unmatched_a:
        hit = next(
            (
                j for j, b in enumerate(toks_b)
                if j not in used_b and ((len(a) == 1 and b.startswith(a)) or (len(b) == 1 and a.startswith(b)))
            ),
            -1,
        )
        if hit >= 0:
            used_b.add(hit)
            initial_matches += 1

    return exact_matches, initial_matches


def _classify_name_pair(name_a: str, name_b: str) -> Tuple[str, float, Optional[str]]:
    """
    Safely compares two extracted name representations without inventing missing components
    or rewriting source word order. Returns (status, similarity, explanatory_note).
    """
    a_raw_toks = _tokenize_name_for_compare(name_a, split_hyphens=False, fold_latin_accents=False)
    b_raw_toks = _tokenize_name_for_compare(name_b, split_hyphens=False, fold_latin_accents=False)

    if not a_raw_toks or not b_raw_toks:
        return "MATERIAL_CONFLICT", 0.0, "Empty token set during comparison."

    if a_raw_toks == b_raw_toks:
        return "EXACT_MATCH", 1.0, None

    # Accent-folded or hyphen-split equivalent representations (never invents tokens)
    a_fold_toks = _tokenize_name_for_compare(name_a, split_hyphens=False, fold_latin_accents=True)
    b_fold_toks = _tokenize_name_for_compare(name_b, split_hyphens=False, fold_latin_accents=True)
    if a_fold_toks == b_fold_toks:
        return "EQUIVALENT_REPRESENTATION", 0.98, "Equivalent character representation (accents/diacritics folded for comparison)."

    a_split_toks = _tokenize_name_for_compare(name_a, split_hyphens=True, fold_latin_accents=True)
    b_split_toks = _tokenize_name_for_compare(name_b, split_hyphens=True, fold_latin_accents=True)
    if a_split_toks == b_split_toks or ("".join(a_fold_toks) == "".join(b_fold_toks)):
        return "PUNCTUATION_VARIATION", 0.96, "Identical character sequence with hyphen/apostrophe spacing variation."

    # Exact token multiset in different order (Given-Middle-Surname vs Surname-Given-Middle)
    if sorted(a_fold_toks) == sorted(b_fold_toks) and len(a_fold_toks) >= 2:
        return "TOKEN_ORDER_MATCH", 0.96, "Exact token set matches across documents with distinct source word order."
    if sorted(a_split_toks) == sorted(b_split_toks) and len(a_split_toks) >= 2:
        return "TOKEN_ORDER_MATCH", 0.95, "Equivalent token set matches across documents with distinct order and punctuation."

    # Bipartite exact + single-letter initial matching (requires >=1 full multi-char match when same length >=2)
    exact_cnt, init_cnt = _align_tokens_exact_and_initials(a_split_toks, b_split_toks)
    total_a, total_b = len(a_split_toks), len(b_split_toks)

    if total_a == total_b and exact_cnt + init_cnt == total_a and (exact_cnt >= 1 or total_a == 1):
        sim = round(max(0.85, (exact_cnt + 0.85 * init_cnt) / max(1, total_a)), 4)
        return "INITIAL_VARIATION", sim, "Initial abbreviation variation across sources; requires human confirmation."

    # Missing component detection (shorter name is a genuine subset of longer name, >=1 full token >=3 chars)
    shorter_toks, longer_toks = (a_split_toks, b_split_toks) if total_a <= total_b else (b_split_toks, a_split_toks)
    if total_a != total_b and (exact_cnt + init_cnt) == len(shorter_toks):
        # Require at least one identical full token of len >= 3 (blocks "A." matching "Anil Kumar")
        used_l: Set[int] = set()
        shared_full = 0
        for st in shorter_toks:
            hit = next((j for j, lt in enumerate(longer_toks) if j not in used_l and st == lt), -1)
            if hit >= 0:
                used_l.add(hit)
                if len(st) >= 3:
                    shared_full += 1
        if shared_full >= 1:
            sim = round(max(0.65, len(shorter_toks) / max(1, len(longer_toks))), 4)
            return "MISSING_COMPONENT_VARIATION", sim, "One source appears to omit name component(s) present in another source."

    # Minor spelling/OCR variation ONLY when all unmatched aligned tokens satisfy conservative typo check
    if total_a == total_b:
        rem_a = list(a_split_toks)
        rem_b = list(b_split_toks)
        for tok in list(rem_a):
            if tok in rem_b:
                rem_a.remove(tok)
                rem_b.remove(tok)
        if rem_a and len(rem_a) == len(rem_b):
            # Pair remaining tokens in sorted order or greedy min edit distance
            paired_ok = True
            avail_b = list(rem_b)
            for ta in rem_a:
                best_j = -1
                best_ed = 999
                for j, tb in enumerate(avail_b):
                    ed = _edit_distance(ta, tb)
                    if ed < best_ed:
                        best_ed = ed
                        best_j = j
                if best_j >= 0 and _is_minor_ocr_or_spelling_variation(ta, avail_b[best_j]):
                    avail_b.pop(best_j)
                else:
                    paired_ok = False
                    break
            if paired_ok and not avail_b:
                ratio = difflib.SequenceMatcher(None, " ".join(sorted(a_split_toks)), " ".join(sorted(b_split_toks))).ratio()
                return "SPELLING_VARIATION", round(ratio, 4), "Minor spelling or OCR variance detected; requires human verification."

    ratio = difflib.SequenceMatcher(None, " ".join(sorted(a_split_toks)), " ".join(sorted(b_split_toks))).ratio()
    return "MATERIAL_CONFLICT", round(ratio, 4), "Material identity conflict across sources."


# ==============================================================================
# 4. Universal Customer Name Extraction & 5-Layer Validation Engine
# ==============================================================================

class UniversalCustomerNameEngine:
    """
    Universal, stateless, request-isolated engine for extracting and validating
    customer/applicant names across document templates and OCR pipelines.
    """

    def extract_and_validate(
        self,
        page_records: List[Dict[str, Any]],
        doc_type: str = "unknown_document",
        parser_candidates: Optional[List[Dict[str, Any]]] = None,
        spatial_associations: Optional[Dict[str, Any]] = None,
        ocr_recheck_fn: Optional[Callable[[np.ndarray], Optional[Tuple[str, float]]]] = None,
    ) -> CustomerNameExtractionResult:
        """
        Executes Phase 1 (Candidate Generation) followed by Phase 2 Layers 1-5
        (OCR Evidence, Layout Association, Component Consistency, Cross-Document
        Comparison, Confidence & Validation Status).
        """
        candidates, rejected = self.extract_candidates(
            page_records=page_records,
            doc_type=doc_type,
            parser_candidates=parser_candidates or [],
            spatial_associations=spatial_associations or {},
        )

        # Layer 1-3: Independent evidence & layout validation per candidate BEFORE cross-doc reconciliation
        validated_cands: List[NameCandidate] = []
        for cand in candidates:
            updated_cand = self._validate_layer1_ocr_evidence(cand, page_records, ocr_recheck_fn=ocr_recheck_fn)
            updated_cand = self._validate_layer2_layout_association(updated_cand, page_records)
            if updated_cand.rejected:
                rejected.append(updated_cand)
            else:
                validated_cands.append(updated_cand)

        if not validated_cands:
            notes = ["No valid non-contaminated customer-name candidates found."]
            if rejected:
                notes.append(f"Rejected {len(rejected)} non-customer or noisy candidate(s).")
            return CustomerNameExtractionResult(
                validation_status=NameValidationStatus.NOT_FOUND,
                validation_errors=["CUSTOMER_NAME_NOT_FOUND"],
                candidates=[],
                rejected_candidates=rejected[:12],
                needs_human_review=False,
                normalization_notes=notes,
            )

        # Rank valid candidates conservatively without letting unlabeled guesses beat labeled matches
        validated_cands.sort(key=self._candidate_rank_key, reverse=True)

        # Layer 4: Cross-Document Comparison across form vs proof / independent sources
        cross_doc = self._validate_layer4_cross_document(validated_cands, page_records)

        # Select primary candidate preserving exact original spelling & word order
        primary = self._select_primary_candidate(validated_cands, cross_doc)

        # Layer 3: Component consistency check (first / middle / last only if explicitly labeled)
        comp_errors = self._validate_layer3_components(primary)

        # Layer 5: Separate confidences & strict validation status
        return self._validate_layer5_finalize(
            primary=primary,
            all_valid=validated_cands,
            rejected=rejected,
            cross_doc=cross_doc,
            component_errors=comp_errors,
            doc_type=doc_type,
            page_count=len(page_records),
        )

    # --------------------------------------------------------------------------
    # Phase 1: Universal Candidate Extraction
    # --------------------------------------------------------------------------

    def extract_candidates(
        self,
        page_records: List[Dict[str, Any]],
        doc_type: str = "unknown_document",
        parser_candidates: Sequence[Dict[str, Any]] = (),
        spatial_associations: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[NameCandidate], List[NameCandidate]]:
        candidates: List[NameCandidate] = []
        rejected: List[NameCandidate] = []
        seen_signatures: Set[Tuple[int, str, str]] = set()

        def _register(cand: NameCandidate) -> None:
            cand.normalized_value = unicodedata.normalize("NFC", re.sub(r"\s{2,}", " ", cand.normalized_value).strip())
            sig = (
                cand.source.page_number or 0,
                cand.normalized_value.casefold(),
                cand.source.extraction_method or "",
            )
            if sig in seen_signatures:
                # Merge duplicate reading conservatively: retain highest OCR confidence & bbox
                target_list = rejected if cand.rejected else candidates
                for existing in target_list:
                    ex_sig = (
                        existing.source.page_number or 0,
                        existing.normalized_value.casefold(),
                        existing.source.extraction_method or "",
                    )
                    if ex_sig == sig:
                        if cand.ocr_confidence > existing.ocr_confidence:
                            existing.ocr_confidence = cand.ocr_confidence
                            existing.source.ocr_confidence = cand.ocr_confidence
                        if existing.source.bounding_box is None and cand.source.bounding_box is not None:
                            existing.source.bounding_box = cand.source.bounding_box
                        if "duplicate_candidate_merged" not in existing.processing_history:
                            existing.processing_history.append("duplicate_candidate_merged")
                        break
                return
            seen_signatures.add(sig)
            if cand.rejected:
                rejected.append(cand)
            else:
                candidates.append(cand)

        # A. Ingest parser-provided candidates cleanly without dropping provenance
        for pc in parser_candidates:
            raw_val = pc.get("value")
            if not raw_val:
                continue
            cleaned, notes = preserve_and_clean_name(raw_val)
            page_num = pc.get("page_number") or 1
            bbox = pc.get("bounding_box")
            ocr_conf = float(pc.get("ocr_confidence", 0.0) or 0.0)
            assoc_conf = float(pc.get("association_confidence", 0.85) or 0.85)
            lbl = pc.get("field_label") or "parser_field"
            doc_src = pc.get("document_source") or "single_document"
            method = pc.get("extraction_method") or "domain_parser"
            nbrs = list(pc.get("neighboring_text") or [])
            ocr_txt = pc.get("ocr_text") or str(raw_val)

            if cleaned is None:
                _register(NameCandidate(
                    original_value=str(raw_val),
                    normalized_value=str(raw_val).strip(),
                    ocr_confidence=ocr_conf,
                    association_confidence=0.0,
                    source_role=pc.get("source_role", "primary_form"),
                    document_source=doc_src,
                    source=NameSourceProvenance(
                        page_number=page_num,
                        bounding_box=bbox,
                        ocr_text=ocr_txt,
                        field_label=lbl,
                        extraction_method=method,
                        ocr_confidence=ocr_conf,
                        neighboring_text=nbrs,
                    ),
                    processing_history=notes,
                    rejected=True,
                    rejection_reasons=notes,
                ))
            else:
                if _is_non_customer_label(lbl) or _is_non_customer_label(ocr_txt):
                    _register(NameCandidate(
                        original_value=cleaned,
                        normalized_value=cleaned,
                        ocr_confidence=ocr_conf,
                        association_confidence=0.0,
                        source_role=pc.get("source_role", "primary_form"),
                        document_source=doc_src,
                        source=NameSourceProvenance(
                            page_number=page_num,
                            bounding_box=bbox,
                            ocr_text=ocr_txt,
                            field_label=lbl,
                            extraction_method=method,
                            ocr_confidence=ocr_conf,
                            neighboring_text=nbrs,
                        ),
                        processing_history=["parser_candidate_rejected_non_customer_label"],
                        rejected=True,
                        rejection_reasons=["non_customer_field_label"],
                    ))
                else:
                    conf_prov = dict(pc.get("confidence_provenance") or {})
                    if not conf_prov:
                        conf_prov = {
                            "raw_ocr_confidence": round(ocr_conf, 4) if ocr_conf > 0 else None,
                            "configured_fallback_confidence": None,
                            "association_confidence": round(assoc_conf, 4),
                            "evidence_source": method,
                        }
                    _register(NameCandidate(
                        original_value=cleaned,
                        normalized_value=cleaned,
                        ocr_confidence=ocr_conf,
                        association_confidence=assoc_conf,
                        source_role=pc.get("source_role", "primary_form"),
                        document_source=doc_src,
                        source=NameSourceProvenance(
                            page_number=page_num,
                            bounding_box=bbox,
                            ocr_text=ocr_txt,
                            field_label=lbl,
                            extraction_method=method,
                            ocr_confidence=ocr_conf,
                            neighboring_text=nbrs,
                        ),
                        first_name=pc.get("first_name"),
                        middle_name=pc.get("middle_name"),
                        last_name=pc.get("last_name"),
                        processing_history=notes + [f"ingested_from:{method}"],
                        confidence_provenance=conf_prov,
                    ))

        # B. Spatial Key-Value Engine candidates (canonical customer keys only)
        if spatial_associations:
            for k in ("customer_name", "applicant_name", "subscriber_name", "full_name"):
                assoc = spatial_associations.get(k)
                if not isinstance(assoc, dict):
                    continue
                if assoc.get("evidence", {}).get("source") == "generic_inline_discovery":
                    continue
                val = assoc.get("value_text")
                lbl = assoc.get("label_text") or k
                if not val:
                    continue
                cleaned, notes = preserve_and_clean_name(val)
                p_num = int(assoc.get("page_number") or 1)
                v_bbox = assoc.get("value_bbox")
                l_bbox = assoc.get("label_bbox")
                ev = assoc.get("evidence") if isinstance(assoc.get("evidence"), dict) else {}
                raw_ev_ocr = ev.get("ocr_confidence") if ev.get("ocr_confidence") is not None else assoc.get("ocr_confidence")
                a_score = float(assoc.get("association_score") or assoc.get("confidence") or 0.80)
                o_conf = float(raw_ev_ocr) if raw_ev_ocr is not None else float(assoc.get("confidence") or 0.0)
                if cleaned and not _is_non_customer_label(lbl) and not re.search(
                    r"\b(?:self[\s\-]?employed|individuat|individual|salaried|have\s+settles?|in\s+my\s+presence|matched\s+the|photograph|would\s+like\s+to)\b",
                    cleaned,
                    re.I,
                ) and len(re.findall(r"[A-Za-z]+", cleaned)) <= 7:
                    _register(NameCandidate(
                        original_value=cleaned,
                        normalized_value=cleaned,
                        ocr_confidence=o_conf,
                        association_confidence=a_score,
                        source_role="labeled_kv",
                        document_source="form" if p_num == 1 and len(page_records) > 1 else ("proof" if p_num > 1 else "single_document"),
                        source=NameSourceProvenance(
                            page_number=p_num,
                            bounding_box=v_bbox,
                            label_bounding_box=l_bbox,
                            ocr_text=val,
                            field_label=lbl,
                            extraction_method=f"spatial_kv:{assoc.get('direction', 'unknown')}",
                            ocr_confidence=o_conf,
                        ),
                        processing_history=notes + ["ingested_from:spatial_kv_engine"],
                        confidence_provenance={
                            "raw_ocr_confidence": round(float(raw_ev_ocr), 4) if raw_ev_ocr is not None else None,
                            "configured_fallback_confidence": None,
                            "association_confidence": round(a_score, 4),
                            "evidence_source": "spatial_kv:evidence.ocr_confidence" if raw_ev_ocr is not None else "spatial_kv:confidence_fallback",
                        },
                    ))

        # C. Direct OCR & Layout Candidate Extraction across every page (kept + low_conf)
        is_multi_page_packet = len(page_records) > 1 and doc_type == "airtel_caf"
        for p_rec in page_records:
            p_num = int(p_rec.get("page_number") or 1)
            kept_lines = list(p_rec.get("lines") or [])
            low_lines = list(p_rec.get("low_confidence_lines") or [])
            all_page_lines = kept_lines + low_lines
            doc_src = (
                "form" if (is_multi_page_packet and p_num == 1)
                else ("proof" if (is_multi_page_packet and p_num > 1) else "single_document")
            )

            self._extract_page_label_candidates(
                all_page_lines=all_page_lines,
                page_num=p_num,
                doc_src=doc_src,
                register_fn=_register,
            )
            self._extract_page_component_candidates(
                all_page_lines=all_page_lines,
                page_num=p_num,
                doc_src=doc_src,
                register_fn=_register,
            )
            self._extract_statutory_and_layout_candidates(
                all_page_lines=all_page_lines,
                page_num=p_num,
                doc_src=doc_src,
                doc_type=doc_type,
                register_fn=_register,
            )

        return candidates, rejected

    def _extract_page_label_candidates(
        self,
        all_page_lines: List[Any],
        page_num: int,
        doc_src: str,
        register_fn: Callable[[NameCandidate], None],
    ) -> None:
        """Extracts inline, right-neighbor, and stacked-below candidates for customer labels."""
        indexed: List[Tuple[int, str, float, Optional[Dict[str, float]], Any]] = []
        for idx, line in enumerate(all_page_lines):
            txt = getattr(line, "text", str(line)).strip()
            if not txt:
                continue
            conf = float(getattr(line, "confidence", 0.0) or 0.0)
            bx = _extract_bbox_dict(line)
            indexed.append((idx, txt, conf, bx, line))

        for i, (idx, txt, conf, bx, _line) in enumerate(indexed):
            # Neighbors (+/- 2 lines) for context contamination auditing
            neighbors = [t for j, (_, t, _, _, _) in enumerate(indexed) if abs(j - i) in (1, 2)]

            # Skip lines belonging to relation/non-customer labels
            if _is_non_customer_label(txt):
                continue

            # Strategy 1: Inline Delimiter ('Customer Name: John Doe' / 'Name - Jane O\'Connor')
            inline_m = re.match(r"^([A-Za-z][A-Za-z\s'.*]{1,42}?)\s*(?:[:：—–|]|\s+-\s+)\s*(.+)$", txt)
            if inline_m:
                raw_lbl, raw_val = inline_m.group(1).strip(), inline_m.group(2).strip()
                role, base_assoc = _match_customer_label(raw_lbl)
                if role == "customer_name":
                    cleaned, notes = preserve_and_clean_name(raw_val)
                    if cleaned:
                        register_fn(NameCandidate(
                            original_value=cleaned,
                            normalized_value=cleaned,
                            ocr_confidence=conf,
                            association_confidence=round(base_assoc, 4),
                            source_role="labeled_kv",
                            document_source=doc_src,
                            source=NameSourceProvenance(
                                page_number=page_num,
                                bounding_box=bx,
                                label_bounding_box=bx,
                                ocr_text=txt,
                                field_label=raw_lbl,
                                extraction_method="ocr_inline_label",
                                ocr_confidence=conf,
                                neighboring_text=neighbors,
                            ),
                            processing_history=notes + ["ocr_inline_label"],
                        ))
                        continue
                    elif notes and notes[0] in ("contractual_poi_pointer", "template_stopword", "form_or_header_noise", "single_character_fragment"):
                        register_fn(NameCandidate(
                            original_value=raw_val.strip(),
                            normalized_value=raw_val.strip(),
                            ocr_confidence=conf,
                            association_confidence=0.0,
                            source_role="labeled_kv",
                            document_source=doc_src,
                            source=NameSourceProvenance(
                                page_number=page_num,
                                bounding_box=bx,
                                label_bounding_box=bx,
                                ocr_text=txt,
                                field_label=raw_lbl,
                                extraction_method="ocr_inline_label",
                                ocr_confidence=conf,
                                neighboring_text=neighbors,
                            ),
                            processing_history=notes + ["ocr_inline_label"],
                            rejected=True,
                            rejection_reasons=notes,
                        ))

            # Strategy 2 & 3: Standalone Label Anchor -> Right-Neighbor / Stacked-Below
            role, base_assoc = _match_customer_label(txt)
            if role != "customer_name" or bx is None:
                continue

            lx1, ly1, lx2, ly2 = bx["x1"], bx["y1"], bx["x2"], bx["y2"]
            l_cy = (ly1 + ly2) / 2.0
            l_h = max(4.0, ly2 - ly1)

            # Bare 'Name' anchors inside Local Reference / Retailer / Distributor / MNP sections must NOT promote contacts as customer
            lbl_norm = _norm_label(txt)
            in_non_cust_section = False
            is_bare_name_label = bool(re.fullmatch(r"name(?:\s+\d+)?", lbl_norm))
            if is_bare_name_label:
                for prev_i in range(i - 1, max(-1, i - 21), -1):
                    _, p_txt, _, p_bx, _ = indexed[prev_i]
                    if p_bx is not None and (ly1 - p_bx["y2"]) > 320.0:
                        continue
                    if _CUSTOMER_SECTION_RESET_RE.search(p_txt):
                        break
                    if _NON_CUSTOMER_SECTION_BANNER_RE.search(p_txt):
                        in_non_cust_section = True
                        break
                    if (i - prev_i) <= 5 and (p_bx is None or (ly1 - p_bx["y2"]) <= 240.0):
                        if _is_non_customer_label(p_txt):
                            in_non_cust_section = True
                            break
                if not in_non_cust_section:
                    for same_i in range(max(0, i - 4), min(len(indexed), i + 5)):
                        if same_i == i:
                            continue
                        _, s_txt, _, s_bx, _ = indexed[same_i]
                        if s_bx is not None and abs(((s_bx["y1"] + s_bx["y2"]) / 2.0) - l_cy) <= max(45.0, l_h * 2.0):
                            if _NON_CUSTOMER_SECTION_BANNER_RE.search(s_txt) or _POS_FOOTER_CONTEXT_RE.search(s_txt):
                                in_non_cust_section = True
                                break

            def _record_rejected_label_value(raw_v: str, raw_c: float, raw_bx: Dict[str, float], method_name: str, rej_notes: List[str], v_nbrs_list: List[str]) -> None:
                register_fn(NameCandidate(
                    original_value=raw_v.strip(),
                    normalized_value=raw_v.strip(),
                    ocr_confidence=raw_c,
                    association_confidence=0.0,
                    source_role="labeled_kv",
                    document_source=doc_src,
                    source=NameSourceProvenance(
                        page_number=page_num,
                        bounding_box=raw_bx,
                        label_bounding_box=bx,
                        ocr_text=raw_v.strip(),
                        field_label=txt,
                        extraction_method=method_name,
                        ocr_confidence=raw_c,
                        neighboring_text=v_nbrs_list,
                    ),
                    processing_history=rej_notes + [method_name],
                    rejected=True,
                    rejection_reasons=rej_notes,
                ))

            best_right: Optional[Tuple[float, str, float, Dict[str, float], List[str]]] = None
            for j, (_, v_txt, v_conf, v_bx, _vline) in enumerate(indexed):
                if j == i or v_bx is None:
                    continue
                vx1, vy1, vx2, vy2 = v_bx["x1"], v_bx["y1"], v_bx["x2"], v_bx["y2"]
                v_cy = (vy1 + vy2) / 2.0
                dx = vx1 - lx2
                dy = abs(v_cy - l_cy)
                if vx1 > lx1 + 10.0 and -12.0 <= dx <= 650.0 and dy <= max(20.0, l_h * 1.1):
                    # Check no intervening non-empty text sits between label and candidate on the same band
                    has_blocker = False
                    for k, (_, _, _, o_bx, _) in enumerate(indexed):
                        if k in (i, j) or o_bx is None:
                            continue
                        ocy = (o_bx["y1"] + o_bx["y2"]) / 2.0
                        if abs(ocy - l_cy) <= max(18.0, l_h * 0.9) and lx2 < o_bx["x1"] and o_bx["x2"] < vx1:
                            has_blocker = True
                            break
                    if has_blocker:
                        continue
                    v_nbrs = [t for m, (_, t, _, _, _) in enumerate(indexed) if abs(m - j) in (1, 2)]
                    if in_non_cust_section:
                        _record_rejected_label_value(v_txt, v_conf, v_bx, "ocr_horizontal_neighbor", ["non_customer_section_context"], v_nbrs)
                        continue
                    v_clean, v_notes = preserve_and_clean_name(v_txt)
                    if v_clean and len(v_clean) <= 2 and v_clean.islower() and float(v_conf or 0.0) < 0.65:
                        _record_rejected_label_value(v_txt, v_conf, v_bx, "ocr_horizontal_neighbor", ["low_conf_short_noise_fragment"], v_nbrs)
                        v_clean = None
                    if v_clean:
                        dist_penalty = min(0.25, max(0.0, dx) / 2600.0 + dy / 200.0)
                        score = round(max(0.50, base_assoc - dist_penalty), 4)
                        if best_right is None or score > best_right[0]:
                            best_right = (score, v_clean, v_conf, v_bx, v_nbrs)
                    elif v_notes and v_notes[0] in ("contractual_poi_pointer", "template_stopword", "form_or_header_noise", "single_character_fragment"):
                        _record_rejected_label_value(v_txt, v_conf, v_bx, "ocr_horizontal_neighbor", v_notes, v_nbrs)

            if best_right is not None:
                sc, v_clean, v_conf, v_bx, v_nbrs = best_right
                register_fn(NameCandidate(
                    original_value=v_clean,
                    normalized_value=v_clean,
                    ocr_confidence=v_conf,
                    association_confidence=sc,
                    source_role="labeled_kv",
                    document_source=doc_src,
                    source=NameSourceProvenance(
                        page_number=page_num,
                        bounding_box=v_bx,
                        label_bounding_box=bx,
                        ocr_text=v_clean,
                        field_label=txt,
                        extraction_method="ocr_horizontal_neighbor",
                        ocr_confidence=v_conf,
                        neighboring_text=v_nbrs,
                    ),
                    processing_history=["ocr_horizontal_neighbor"],
                ))
                continue

            # Stacked down-scan ONLY when there is no right-neighbor candidate
            best_below: Optional[Tuple[float, str, float, Dict[str, float], List[str]]] = None
            for j, (_, v_txt, v_conf, v_bx, _vline) in enumerate(indexed):
                if j == i or v_bx is None:
                    continue
                vx1, vy1, vx2, vy2 = v_bx["x1"], v_bx["y1"], v_bx["x2"], v_bx["y2"]
                v_dist = vy1 - ly2
                if -2.0 <= v_dist <= max(90.0, l_h * 3.5):
                    overlap_w = max(0.0, min(lx2, vx2) - max(lx1, vx1))
                    if overlap_w > 0 or abs(vx1 - lx1) <= 45.0:
                        if _is_non_customer_label(v_txt):
                            continue
                        v_nbrs = [t for m, (_, t, _, _, _) in enumerate(indexed) if abs(m - j) in (1, 2)]
                        if in_non_cust_section:
                            _record_rejected_label_value(v_txt, v_conf, v_bx, "ocr_vertical_below", ["non_customer_section_context"], v_nbrs)
                            continue
                        v_clean, v_notes = preserve_and_clean_name(v_txt)
                        if v_clean:
                            score = round(max(0.45, base_assoc - 0.12 - (max(0.0, v_dist) / 400.0)), 4)
                            if best_below is None or score > best_below[0]:
                                best_below = (score, v_clean, v_conf, v_bx, v_nbrs)
                        elif v_notes and v_notes[0] in ("contractual_poi_pointer", "template_stopword", "form_or_header_noise", "single_character_fragment"):
                            _record_rejected_label_value(v_txt, v_conf, v_bx, "ocr_vertical_below", v_notes, v_nbrs)

            if best_below is not None:
                sc, v_clean, v_conf, v_bx, v_nbrs = best_below
                register_fn(NameCandidate(
                    original_value=v_clean,
                    normalized_value=v_clean,
                    ocr_confidence=v_conf,
                    association_confidence=sc,
                    source_role="labeled_kv",
                    document_source=doc_src,
                    source=NameSourceProvenance(
                        page_number=page_num,
                        bounding_box=v_bx,
                        label_bounding_box=bx,
                        ocr_text=v_clean,
                        field_label=txt,
                        extraction_method="ocr_vertical_below",
                        ocr_confidence=v_conf,
                        neighboring_text=v_nbrs,
                    ),
                    processing_history=["ocr_vertical_below"],
                ))

    def _extract_page_component_candidates(
        self,
        all_page_lines: List[Any],
        page_num: int,
        doc_src: str,
        register_fn: Callable[[NameCandidate], None],
    ) -> None:
        """
        Extracts explicitly labeled component fields (First Name / Given Names / Middle Name /
        Surname / Last Name) without fabricating splits from unlabeled strings.
        Assembles component-backed full name strictly in document reading order.
        """
        comp_values: Dict[str, Tuple[str, float, Optional[Dict[str, float]], str, int]] = {}
        indexed = [
            (idx, getattr(l, "text", str(l)).strip(), float(getattr(l, "confidence", 0.0) or 0.0), _extract_bbox_dict(l))
            for idx, l in enumerate(all_page_lines)
            if getattr(l, "text", str(l)).strip()
        ]

        for order_i, (idx, txt, conf, bx) in enumerate(indexed):
            m = re.match(r"^([A-Za-z\s'.*]{3,32}?)\s*(?:[:：—–|]|\s+-\s+)\s*(.+)$", txt)
            if not m:
                continue
            lbl, val = m.group(1).strip(), m.group(2).strip()
            comp_key, _ = _match_customer_label(lbl)
            if comp_key in ("first_name", "middle_name", "last_name"):
                cleaned, _ = preserve_and_clean_name(val, allow_single_initial=True)
                if cleaned and comp_key not in comp_values:
                    y_pos = bx["y1"] if bx else float(order_i * 10)
                    comp_values[comp_key] = (cleaned, conf, bx, txt, int(y_pos))

        if comp_values and ("first_name" in comp_values or "last_name" in comp_values):
            # Assemble components strictly preserving document order unless Given+Surname standard pair
            ordered_items = sorted(comp_values.items(), key=lambda kv: kv[1][4])
            # If template explicitly labels Given Name + Surname (like Passports), natural full name
            # follows Given + Middle + Surname only as a labeled component assembly with clear provenance.
            f_val = comp_values.get("first_name", (None,))[0]
            m_val = comp_values.get("middle_name", (None,))[0]
            l_val = comp_values.get("last_name", (None,))[0]

            doc_order_parts = [kv[1][0] for kv in ordered_items]
            assembled = " ".join(doc_order_parts).strip()
            # Prefer Given + Middle + Last when both Given Names and Surname are explicitly present
            # AND also record exact document order note
            notes = ["assembled_from_explicit_component_labels"]
            if f_val and l_val:
                comp_seq = [p for p in (f_val, m_val, l_val) if p]
                canonical_seq = " ".join(comp_seq).strip()
                if canonical_seq != assembled:
                    notes.append(f"document_component_order:{assembled}")
                assembled = canonical_seq

            confs = [v[1] for v in comp_values.values() if v[1] > 0]
            avg_conf = float(np.mean(confs)) if confs else 0.0
            first_bx = ordered_items[0][1][2]
            raw_joined = " | ".join(v[3] for v in comp_values.values())
            register_fn(NameCandidate(
                original_value=assembled,
                normalized_value=assembled,
                ocr_confidence=round(avg_conf, 4),
                association_confidence=0.90 if (f_val and l_val) else 0.72,
                source_role="component_labeled",
                document_source=doc_src,
                source=NameSourceProvenance(
                    page_number=page_num,
                    bounding_box=first_bx,
                    ocr_text=raw_joined,
                    field_label="explicit_name_components",
                    extraction_method="labeled_components",
                    ocr_confidence=round(avg_conf, 4),
                ),
                first_name=f_val,
                middle_name=m_val,
                last_name=l_val,
                processing_history=notes,
            ))

    def _extract_statutory_and_layout_candidates(
        self,
        all_page_lines: List[Any],
        page_num: int,
        doc_src: str,
        doc_type: str,
        register_fn: Callable[[NameCandidate], None],
    ) -> None:
        """Handles Aadhaar / PAN / Voter ID / Resume / statutory layouts dynamically without name hardcoding."""
        lines_data: List[Tuple[int, str, float, Optional[Dict[str, float]]]] = []
        for idx, l in enumerate(all_page_lines):
            t = getattr(l, "text", str(l)).strip()
            if t:
                lines_data.append((idx, t, float(getattr(l, "confidence", 0.0) or 0.0), _extract_bbox_dict(l)))

        if not lines_data:
            return

        full_upper = "\n".join(t.upper() for _, t, _, _ in lines_data)
        is_application_form_page = (
            doc_src == "form"
            or bool(re.search(
                r"\b(?:customer\s*application\s*form|caf\b|subscriber\s*details|"
                r"declaration\s*by\s*(?:customer|subscriber|applicant)|"
                r"mobile\s*number\s*portability|porting\s*details|tariff\s*plan)\b",
                full_upper,
                re.I,
            ))
        )
        is_voter_page = (
            not is_application_form_page
            and (
                doc_type == "voter_id"
                or any(k in full_upper for k in ("ELECTION COMMISSION", "ELECTOR'SNAME", "ELECTOR'S NAME", "ELECTORS NAME", "IDENTITYCARD", "IDENTITY CARD"))
            )
        )
        is_household_page = (not is_application_form_page) and ("HOUSEHOLD CARD" in full_upper)
        has_ocr_gov_india = bool(_OCR_GOV_INDIA_RE.search(full_upper)) or any(
            k in full_upper for k in ("GOVERNMENT OF INDIA", "REPUBLIC OF INDIA")
        )
        is_aadhaar_page = (
            not is_application_form_page
            and not is_voter_page
            and not is_household_page
            and (
                doc_type == "aadhaar_card"
                or any(k in full_upper for k in ("UNIQUE IDENTIFICATION", "UIDAI", "MERA AADHAAR", "YOUR AADHAAR"))
                or bool(re.search(r"ENROLL?MENT\s*NO", full_upper, re.I))
                or (
                    (doc_src == "proof" or page_num > 1)
                    and has_ocr_gov_india
                    and bool(re.search(r"(?:\b(?:s\s*[/\\]\s*o|d\s*[/\\]\s*o|w\s*[/\\]\s*o|c\s*[/\\]\s*o|dob|year\s+of\s+birth)\b|^\s*father\s*[:：])", full_upper, re.I | re.M))
                )
            )
        )
        is_pan_page = (
            not is_application_form_page
            and (doc_type == "pan_card" or "INCOME TAX DEPARTMENT" in full_upper or "PERMANENT ACCOUNT NUMBER" in full_upper)
        )

        # 1. Aadhaar dynamic layout: lines directly preceding S/O, D/O, W/O, C/O, Father:, DOB, Male/Female
        if is_aadhaar_page:
            rel_markers = re.compile(r"(?:\b(?:s\s*[/\\]\s*o|d\s*[/\\]\s*o|w\s*[/\\]\s*o|c\s*[/\\]\s*o|dob|do8|year\s+of\s+birth|male|female)\b|^\s*father\s*[:：])", re.I)
            for i, (_, txt, conf, bx) in enumerate(lines_data):
                if rel_markers.search(txt):
                    # Look 1-2 lines above marker, preferring closest English/Latin or valid script line
                    for back in (1, 2):
                        if i - back < 0:
                            continue
                        _, cand_raw, c_conf, c_bx = lines_data[i - back]
                        if cand_raw.lower().strip() == "to":
                            continue
                        if _is_non_customer_label(cand_raw) or rel_markers.search(cand_raw):
                            continue
                        cleaned, notes = preserve_and_clean_name(cand_raw)
                        if cleaned:
                            nbrs = [lines_data[k][1] for k in range(max(0, i - back - 1), min(len(lines_data), i + 2)) if k != i - back]
                            scripts = detect_scripts_in_text(cleaned)
                            assoc = 0.88 if back == 1 else 0.80
                            if "Latin" not in scripts and len(scripts) > 0:
                                assoc = min(assoc, 0.74)
                            register_fn(NameCandidate(
                                original_value=cleaned,
                                normalized_value=cleaned,
                                ocr_confidence=c_conf,
                                association_confidence=assoc,
                                source_role="identity_proof",
                                document_source="proof" if (doc_src == "proof" or page_num > 1) else doc_src,
                                source=NameSourceProvenance(
                                    page_number=page_num,
                                    bounding_box=c_bx,
                                    ocr_text=cand_raw,
                                    field_label="aadhaar_holder_pre_relation",
                                    extraction_method="aadhaar_statutory_layout",
                                    ocr_confidence=c_conf,
                                    neighboring_text=nbrs,
                                ),
                                processing_history=notes + ["aadhaar_statutory_layout"],
                            ))
                            break

        # 1b. Voter ID explicit Elector's Name layout (handles fused OCR like "Elector'sName :R. RAVI")
        if is_voter_page:
            for i, (_, txt, c_conf, c_bx) in enumerate(lines_data):
                if _is_non_customer_label(txt):
                    continue
                m_el = re.search(r"elector(?:'?s)?\s*name\s*[:：\-]?\s*(.+)$", txt, re.I)
                if m_el:
                    cleaned, notes = preserve_and_clean_name(m_el.group(1))
                    if cleaned:
                        nbrs = [lines_data[k][1] for k in range(max(0, i - 1), min(len(lines_data), i + 2)) if k != i]
                        register_fn(NameCandidate(
                            original_value=cleaned,
                            normalized_value=cleaned,
                            ocr_confidence=c_conf,
                            association_confidence=0.90,
                            source_role="identity_proof",
                            document_source="proof" if (doc_src == "proof" or page_num > 1) else doc_src,
                            source=NameSourceProvenance(
                                page_number=page_num,
                                bounding_box=c_bx,
                                ocr_text=txt,
                                field_label="Elector's Name",
                                extraction_method="voter_id_statutory_layout",
                                ocr_confidence=c_conf,
                                neighboring_text=nbrs,
                            ),
                            processing_history=notes + ["voter_id_statutory_layout"],
                        ))
                        break

        # 1c. Household Card Head of Household layout (handles OCR variants like 'Nameof Hesd of' -> ':KOTLA.RAMESH')
        if is_household_page:
            for i, (_, txt, c_conf, c_bx) in enumerate(lines_data):
                m_hh = re.search(r"name\s*of\s*he[as]d\s*of(?:\s*hous[ec]hold)?\s*[:：\-]?\s*(.+)$", txt, re.I)
                cand_raw_hh = m_hh.group(1).strip() if m_hh else ""
                val_bx_hh = c_bx
                val_conf_hh = c_conf
                if not cand_raw_hh and re.search(r"name\s*of\s*he[as]d\s*of", txt, re.I) and c_bx is not None:
                    l_cy = (c_bx["y1"] + c_bx["y2"]) / 2.0
                    l_h = max(8.0, c_bx["y2"] - c_bx["y1"])
                    for j, (_, v_txt, v_conf, v_bx) in enumerate(lines_data):
                        if j == i or v_bx is None:
                            continue
                        v_cy = (v_bx["y1"] + v_bx["y2"]) / 2.0
                        if v_bx["x1"] > c_bx["x2"] - 10.0 and abs(v_cy - l_cy) <= max(35.0, l_h * 1.3):
                            cand_raw_hh = v_txt.strip()
                            val_bx_hh = v_bx
                            val_conf_hh = v_conf
                            break
                if cand_raw_hh and not _is_non_customer_label(cand_raw_hh):
                    cleaned, notes = preserve_and_clean_name(cand_raw_hh)
                    if cleaned:
                        register_fn(NameCandidate(
                            original_value=cleaned,
                            normalized_value=cleaned,
                            ocr_confidence=val_conf_hh,
                            association_confidence=0.88,
                            source_role="identity_proof",
                            document_source="proof" if (doc_src == "proof" or page_num > 1) else doc_src,
                            source=NameSourceProvenance(
                                page_number=page_num,
                                bounding_box=val_bx_hh,
                                label_bounding_box=c_bx,
                                ocr_text=cand_raw_hh,
                                field_label="Name of Head of Household",
                                extraction_method="household_card_statutory_layout",
                                ocr_confidence=val_conf_hh,
                            ),
                            processing_history=notes + ["household_card_statutory_layout"],
                        ))
                        break

        # 2. PAN layout: 1st clean person line after header (and before Father's Name)
        if is_pan_page:
            header_idx = -1
            for i, (_, txt, _, _) in enumerate(lines_data):
                if any(k in txt.upper() for k in ("INCOME TAX DEPARTMENT", "PERMANENT ACCOUNT NUMBER", "GOVT. OF INDIA", "GOVT OF INDIA")):
                    header_idx = i
                    break
            if header_idx >= 0:
                for k in range(header_idx + 1, min(len(lines_data), header_idx + 5)):
                    _, cand_raw, c_conf, c_bx = lines_data[k]
                    if re.search(r"father", cand_raw, re.I):
                        break  # Do not walk past explicit Father's Name section!
                    if ":" in cand_raw or _is_non_customer_label(cand_raw):
                        continue
                    cleaned, notes = preserve_and_clean_name(cand_raw)
                    if cleaned:
                        nbrs = [lines_data[m][1] for m in range(max(0, k - 1), min(len(lines_data), k + 2)) if m != k]
                        register_fn(NameCandidate(
                            original_value=cleaned,
                            normalized_value=cleaned,
                            ocr_confidence=c_conf,
                            association_confidence=0.84,
                            source_role="identity_proof",
                            document_source="proof" if page_num > 1 else doc_src,
                            source=NameSourceProvenance(
                                page_number=page_num,
                                bounding_box=c_bx,
                                ocr_text=cand_raw,
                                field_label="pan_cardholder_line",
                                extraction_method="pan_statutory_layout",
                                ocr_confidence=c_conf,
                                neighboring_text=nbrs,
                            ),
                            processing_history=notes + ["pan_statutory_layout"],
                        ))
                        break

        # 3. Resume top-header unlabeled heuristic (clearly marked NEEDS_REVIEW via moderate assoc)
        if doc_type == "resume" and page_num == 1:
            for i, (_, txt, conf, bx) in enumerate(lines_data[:8]):
                cleaned, notes = preserve_and_clean_name(txt)
                if cleaned and not any(k in cleaned.lower() for k in ("resume", "curriculum", "vitae", "summary", "profile", "skills")):
                    register_fn(NameCandidate(
                        original_value=cleaned,
                        normalized_value=cleaned,
                        ocr_confidence=conf,
                        association_confidence=0.68,
                        source_role="header_heuristic",
                        document_source=doc_src,
                        source=NameSourceProvenance(
                            page_number=page_num,
                            bounding_box=bx,
                            ocr_text=txt,
                            field_label=None,
                            extraction_method="resume_header_heuristic",
                            ocr_confidence=conf,
                        ),
                        processing_history=notes + ["unlabeled_header_heuristic"],
                    ))
                    break

    # --------------------------------------------------------------------------
    # Phase 2: Layers 1–5 Validation
    # --------------------------------------------------------------------------

    def _validate_layer1_ocr_evidence(
        self,
        cand: NameCandidate,
        page_records: List[Dict[str, Any]],
        ocr_recheck_fn: Optional[Callable[[np.ndarray], Optional[Tuple[str, float]]]] = None,
    ) -> NameCandidate:
        reasons = list(cand.rejection_reasons)
        history = list(cand.processing_history)
        val = cand.normalized_value
        ocr_conf = cand.ocr_confidence

        # Match against raw page OCR records (lines + low_confidence_lines)
        matched_line_conf: Optional[float] = None
        for p_rec in page_records:
            if cand.source.page_number and p_rec.get("page_number") != cand.source.page_number:
                continue
            raw_pool = list(p_rec.get("lines") or []) + list(p_rec.get("low_confidence_lines") or [])
            for ln in raw_pool:
                l_txt = getattr(ln, "text", str(ln))
                if val.casefold() in l_txt.casefold():
                    l_conf = float(getattr(ln, "confidence", 0.0) or 0.0)
                    if matched_line_conf is None or l_conf > matched_line_conf:
                        matched_line_conf = l_conf
                    if cand.source.bounding_box is None:
                        cand.source.bounding_box = _extract_bbox_dict(ln)
            if ocr_conf <= 0.0 and matched_line_conf is not None:
                ocr_conf = matched_line_conf

        cand.ocr_confidence = round(ocr_conf, 4)

        # Optional crop revisit if OCR confidence is low and page image + bbox are available
        if ocr_conf < 0.78 and cand.source.bounding_box is not None and ocr_recheck_fn is not None:
            p_rec = next((p for p in page_records if p.get("page_number") == cand.source.page_number), None)
            p_img = p_rec.get("image") if p_rec else None
            if isinstance(p_img, np.ndarray) and p_img.size > 0:
                bx = cand.source.bounding_box
                h, w = p_img.shape[:2]
                x1 = max(0, int(bx["x1"]) - 4)
                y1 = max(0, int(bx["y1"]) - 4)
                x2 = min(w, int(bx["x2"]) + 4)
                y2 = min(h, int(bx["y2"]) + 4)
                if x2 > x1 and y2 > y1:
                    crop = p_img[y1:y2, x1:x2]
                    re_res = ocr_recheck_fn(crop)
                    if re_res and re_res[0]:
                        alt_txt, alt_conf = re_res
                        history.append(f"crop_recheck:{alt_txt}({alt_conf:.2f})")

        # Flag potential OCR confusion patterns without silently altering source characters
        if re.search(r"(?:^|\s)[A-Za-z]*[0158$][A-Za-z]*(?:\s|$)", val):
            history.append("ocr_confusion_alnum_detected")
            reasons.append("OCR_CONFUSION_DETECTED")
        if re.search(r"(.)\1{3,}", val.replace(" ", "")):
            history.append("ocr_repeated_glyph_anomaly")
            reasons.append("OCR_REPEATED_CHAR_ANOMALY")

        # Low-confidence or missing OCR source warning (retained, never dropped; never fabricate confidence)
        is_vlm_fallback = (
            str(cand.source.extraction_method or "").startswith("htr_qwen_roi")
            or cand.confidence_provenance.get("configured_fallback_confidence") is not None
        )
        if is_vlm_fallback:
            history.append("unverified_vlm_fallback_confidence")
            reasons.append("UNVERIFIED_VLM_FALLBACK_CONFIDENCE")
        if ocr_conf <= 0.0:
            history.append("missing_ocr_confidence_evidence")
            reasons.append("MISSING_OCR_CONFIDENCE")
        elif ocr_conf < 0.50:
            history.append("low_confidence_ocr_source_below_0.5")
            reasons.append("LOW_OCR_CONFIDENCE")
        elif ocr_conf < 0.78:
            history.append("sub_threshold_ocr_confidence")
            reasons.append("UNCERTAIN_OCR_CONFIDENCE")

        scripts = detect_scripts_in_text(val)
        if any(s in ("Telugu", "Devanagari", "Tamil", "OtherUnicodeScript") for s in scripts):
            history.append(f"non_latin_script:{'+'.join(scripts)}")
            # Active PP-OCRv3 dictionary is Latin/Chinese-focused unless verified natively
            reasons.append("SCRIPT_REQUIRES_VERIFICATION")

        cand.processing_history = history
        cand.rejection_reasons = reasons
        return cand

    @staticmethod
    def _bbox_is_valid_geometry(bx: Dict[str, float], page_w: float, page_h: float) -> Tuple[bool, Optional[str]]:
        x1, y1 = float(bx.get("x1", 0.0)), float(bx.get("y1", 0.0))
        x2, y2 = float(bx.get("x2", 0.0)), float(bx.get("y2", 0.0))
        if x2 <= x1 or y2 <= y1:
            return False, "DEGENERATE_BOUNDING_BOX"
        if x1 < -5.0 or y1 < -5.0 or (page_w > 0 and x2 > page_w * 1.05) or (page_h > 0 and y2 > page_h * 1.05):
            return False, "OUT_OF_BOUNDS_BOUNDING_BOX"
        if (y2 - y1) < 3.0 or (page_w > 0 and (x2 - x1) > page_w * 0.96):
            return False, "IMPLAUSIBLE_BOUNDING_BOX"
        return True, None

    @staticmethod
    def _collect_non_customer_page_entries(page_rec: Optional[Dict[str, Any]]) -> List[Tuple[str, str, Optional[Dict[str, float]]]]:
        """Collects normalized non-customer/relative lines and values from a page without promoting them."""
        if not page_rec:
            return []
        entries: List[Tuple[str, str, Optional[Dict[str, float]]]] = []
        raw_pool = list(page_rec.get("lines") or []) + list(page_rec.get("low_confidence_lines") or [])
        for ln in raw_pool:
            l_txt = getattr(ln, "text", str(ln)).strip()
            if not l_txt or not _is_non_customer_label(l_txt):
                continue
            bx = _extract_bbox_dict(ln)
            val_part = ""
            m_val = re.search(r"[:：\-–—|]\s*(.+)$", l_txt)
            if m_val:
                val_part = m_val.group(1).strip()
            entries.append((l_txt, val_part, bx))
        return entries

    def _validate_layer2_layout_association(
        self,
        cand: NameCandidate,
        page_records: List[Dict[str, Any]],
    ) -> NameCandidate:
        reasons = list(cand.rejection_reasons)
        history = list(cand.processing_history)
        lbl = cand.source.field_label or ""
        method = (cand.source.extraction_method or "").strip()

        if not method:
            reasons.append("MISSING_PROVENANCE_METHOD")
            cand.association_confidence = min(cand.association_confidence, 0.50)

        if _is_non_customer_label(lbl) or preserve_and_clean_name(cand.original_value)[0] is None:
            cand.rejected = True
            cand.association_confidence = 0.0
            rej_code = "REJECTED_NON_CUSTOMER_LABEL" if _is_non_customer_label(lbl) else "REJECTED_INVALID_NAME_NOISE"
            reasons.append(rej_code)
            cand.processing_history = history + [f"layer2_{rej_code.lower()}"]
            cand.rejection_reasons = reasons
            return cand

        if (
            cand.source_role in ("primary_form", "labeled_kv")
            and lbl in ("", "parser_field", "unknown")
        ):
            reasons.append("INSUFFICIENT_FIELD_EVIDENCE")
            cand.association_confidence = min(cand.association_confidence, 0.60)

        page_rec = next((p for p in page_records if p.get("page_number") == cand.source.page_number), None)
        page_w = float((page_rec or {}).get("width") or 0.0)
        page_h = float((page_rec or {}).get("height") or 0.0)

        # Verify valid bbox geometry + label-to-value spatial alignment
        bx = cand.source.bounding_box
        lbx = cand.source.label_bounding_box
        if bx is not None:
            geom_ok, geom_err = self._bbox_is_valid_geometry(bx, page_w, page_h)
            if not geom_ok and geom_err:
                reasons.append(geom_err)
                cand.association_confidence = min(cand.association_confidence, 0.50)
            elif lbx is not None and method != "ocr_inline_label":
                vx1, vy1, vx2, vy2 = float(bx["x1"]), float(bx["y1"]), float(bx["x2"]), float(bx["y2"])
                lx1, ly1, lx2, ly2 = float(lbx["x1"]), float(lbx["y1"]), float(lbx["x2"]), float(lbx["y2"])
                v_cy = (vy1 + vy2) / 2.0
                l_cy = (ly1 + ly2) / 2.0
                # Value far above label or wildly distant vertically (> 220px) is a misassociation
                if vy2 < ly1 - 40.0 or (vy1 - ly2) > 220.0:
                    reasons.append("INCORRECT_BBOX_ASSOCIATION")
                    cand.association_confidence = min(cand.association_confidence, 0.45)
                # Inline horizontal method where value bbox lies completely to the left of label bbox
                elif "horizontal" in method.lower() and vx2 < lx1 - 10.0 and abs(v_cy - l_cy) < 40.0:
                    reasons.append("INCORRECT_BBOX_ASSOCIATION")
                    cand.association_confidence = min(cand.association_confidence, 0.45)
        elif cand.source_role in ("labeled_kv", "primary_form", "component_labeled") and page_records:
            reasons.append("MISSING_BOUNDING_BOX")

        # Check non-customer/relative spatial & text collision on the same page
        non_cust_entries = self._collect_non_customer_page_entries(page_rec)
        cand_toks = _tokenize_name_for_compare(cand.normalized_value, split_hyphens=True)
        for rel_line, rel_val, rel_bx in non_cust_entries:
            # If value bbox matches the exact same horizontal band as a relative/retailer label to its immediate left
            if bx is not None and rel_bx is not None:
                v_cy = (float(bx["y1"]) + float(bx["y2"])) / 2.0
                r_cy = (float(rel_bx["y1"]) + float(rel_bx["y2"])) / 2.0
                if (
                    cand.source.extraction_method != "ocr_inline_label"
                    and abs(v_cy - r_cy) <= 18.0
                    and float(rel_bx["x2"]) <= float(bx["x1"]) + 10.0
                    and (float(bx["x1"]) - float(rel_bx["x2"])) <= 450.0
                    and (lbx is None or abs(((float(lbx["y1"]) + float(lbx["y2"])) / 2.0) - v_cy) > 25.0)
                ):
                    reasons.append("INCORRECT_BBOX_ASSOCIATION_RELATIVE_ROW")
                    cand.association_confidence = min(cand.association_confidence, 0.45)
                    break
            # Flag ambiguity ONLY if unlabeled heuristic collided identically with a relative line
            if cand.source_role == "header_heuristic" and rel_val:
                rel_toks = _tokenize_name_for_compare(rel_val, split_hyphens=True)
                if cand_toks and rel_toks and cand_toks == rel_toks:
                    reasons.append("RELATIVE_NAME_COLLISION")
                    cand.association_confidence = min(cand.association_confidence, 0.50)

        if cand.source.neighboring_text:
            if cand.source_role not in ("identity_proof", "primary_form", "labeled_kv") and any(
                _is_non_customer_label(n) for n in cand.source.neighboring_text[:1]
            ):
                reasons.append("ADJACENT_RELATION_CONTEXT")
                cand.association_confidence = min(cand.association_confidence, 0.55)

        if cand.source_role == "header_heuristic":
            reasons.append("UNLABELED_HEADER_HEURISTIC")

        cand.processing_history = history + ["layer2_layout_checked"]
        cand.rejection_reasons = reasons
        return cand

    def _validate_layer3_components(self, primary: NameCandidate) -> List[str]:
        """Checks consistency ONLY when explicit component labels were extracted."""
        errors: List[str] = []
        full = primary.normalized_value
        comps = [c for c in (primary.first_name, primary.middle_name, primary.last_name) if c]
        if comps:
            full_tokens = _tokenize_name_for_compare(full, split_hyphens=True)
            for comp in comps:
                c_tokens = _tokenize_name_for_compare(comp, split_hyphens=True)
                if not all(ct in full_tokens for ct in c_tokens):
                    errors.append(f"COMPONENT_MISMATCH:{comp}")
        return errors

    @staticmethod
    def _independent_source_status(cand: NameCandidate, comp_errors: Sequence[str] = ()) -> Dict[str, Any]:
        """Evaluates independent Form/Proof candidate readiness before cross-document reconciliation."""
        ocr_c = max(0.0, min(1.0, float(cand.ocr_confidence)))
        assoc_c = max(0.0, min(1.0, float(cand.association_confidence)))
        errs = list(cand.rejection_reasons) + list(comp_errors)
        if comp_errors or cand.rejected:
            st = NameValidationStatus.MISMATCH.value
        elif errs or ocr_c < 0.78 or assoc_c < 0.75:
            st = NameValidationStatus.NEEDS_REVIEW.value
        else:
            st = NameValidationStatus.VERIFIED.value
        return {
            "candidate": cand.original_value,
            "page_number": cand.source.page_number,
            "field_label": cand.source.field_label,
            "extraction_method": cand.source.extraction_method,
            "ocr_confidence": round(ocr_c, 4),
            "association_confidence": round(assoc_c, 4),
            "validation_status": st,
            "errors": errs,
        }

    @staticmethod
    def _provenance_channel(cand: NameCandidate) -> str:
        """Maps a candidate to its true provenance channel without inventing missing sources."""
        if cand.document_source in ("form", "proof"):
            return cand.document_source
        method = (cand.source.extraction_method or "").lower()
        if "egm" in method or cand.document_source == "egm":
            return "egm"
        if "spatial_kv" in method or cand.document_source == "spatial_kv":
            return "spatial_kv"
        if "domain_extractor" in method or "domain_parser" in method or "caf_form_parser" in method:
            return "domain_parser"
        return "ocr"

    def _validate_layer4_cross_document(
        self,
        valid_cands: List[NameCandidate],
        page_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # Summarize comparisons across whichever provenance channels are actually available
        channel_best: Dict[str, NameCandidate] = {}
        for c in valid_cands:
            ch = self._provenance_channel(c)
            if ch not in channel_best:
                channel_best[ch] = c

        source_comparisons: List[Dict[str, Any]] = []
        avail_channels = list(channel_best.keys())
        for i in range(len(avail_channels)):
            for j in range(i + 1, len(avail_channels)):
                c1_name, c2_name = avail_channels[i], avail_channels[j]
                cand1, cand2 = channel_best[c1_name], channel_best[c2_name]
                st, sim, note = _classify_name_pair(cand1.normalized_value, cand2.normalized_value)
                source_comparisons.append({
                    "left_channel": c1_name,
                    "right_channel": c2_name,
                    "left_value": cand1.original_value,
                    "right_value": cand2.original_value,
                    "status": st,
                    "similarity": sim,
                    "note": note,
                })

        form_cands = [c for c in valid_cands if c.document_source == "form"]
        proof_cands = [c for c in valid_cands if c.document_source == "proof"]

        independent_validations: Dict[str, Any] = {}
        if form_cands:
            independent_validations["form"] = self._independent_source_status(
                form_cands[0], self._validate_layer3_components(form_cands[0])
            )
        if proof_cands:
            independent_validations["proof"] = self._independent_source_status(
                proof_cands[0], self._validate_layer3_components(proof_cands[0])
            )

        if not form_cands or not proof_cands:
            conflict_pairs = [sc for sc in source_comparisons if sc["status"] == "MATERIAL_CONFLICT"]
            review_pairs = [
                sc for sc in source_comparisons
                if sc["status"] in ("INITIAL_VARIATION", "SPELLING_VARIATION", "MISSING_COMPONENT_VARIATION")
            ]
            return {
                "applicable": False,
                "status": "SINGLE_SOURCE_ONLY",
                "form_candidate": form_cands[0].original_value if form_cands else None,
                "proof_candidate": proof_cands[0].original_value if proof_cands else None,
                "available_channels": avail_channels,
                "source_comparisons": source_comparisons,
                "independent_validations": independent_validations,
                "provenance_conflict": bool(conflict_pairs),
                "provenance_ambiguous": bool(review_pairs),
            }

        f_best = form_cands[0]
        p_best = proof_cands[0]
        status, similarity, note = _classify_name_pair(f_best.normalized_value, p_best.normalized_value)

        both_sources_verified = (
            independent_validations["form"]["validation_status"] == NameValidationStatus.VERIFIED.value
            and independent_validations["proof"]["validation_status"] == NameValidationStatus.VERIFIED.value
        )

        res: Dict[str, Any] = {
            "applicable": True,
            "status": status,
            "similarity": similarity,
            "form_candidate": f_best.original_value,
            "proof_candidate": p_best.original_value,
            "form_confidence": f_best.ocr_confidence,
            "proof_confidence": p_best.ocr_confidence,
            "available_channels": avail_channels,
            "source_comparisons": source_comparisons,
            "independent_validations": independent_validations,
            "both_sources_independently_verified": both_sources_verified,
        }
        if note:
            res["note"] = note
        return res

    @staticmethod
    def _candidate_rank_key(cand: NameCandidate) -> Tuple[int, float, float, float, int]:
        reasons = set(cand.rejection_reasons)
        has_missing = "MISSING_OCR_CONFIDENCE" in reasons or cand.ocr_confidence <= 0.0
        has_low = "LOW_OCR_CONFIDENCE" in reasons or cand.ocr_confidence < 0.50
        has_header = "UNLABELED_HEADER_HEURISTIC" in reasons or cand.source_role == "header_heuristic"
        has_soft_err = any(
            err in (
                "LOW_OCR_CONFIDENCE",
                "UNCERTAIN_OCR_CONFIDENCE",
                "UNVERIFIED_VLM_FALLBACK_CONFIDENCE",
                "UNLABELED_HEADER_HEURISTIC",
                "OCR_CONFUSION_DETECTED",
            )
            for err in reasons
        )
        alpha_only = re.sub(r"[^A-Za-z]", "", cand.normalized_value)
        toks_alpha = re.findall(r"[A-Za-z]+", cand.normalized_value)
        is_weak_short_fragment = (
            len(alpha_only) <= 2
            and cand.source_role != "component_labeled"
            and cand.ocr_confidence < 0.85
        )
        is_sub_threshold_single_tok = (
            len(toks_alpha) == 1
            and cand.document_source == "form"
            and cand.ocr_confidence < 0.72
            and not str(cand.source.extraction_method or "").startswith("htr_qwen_roi")
        )
        if has_missing or has_low or has_header:
            tier = 0
        elif is_weak_short_fragment:
            tier = 1
        elif not has_soft_err and cand.association_confidence >= 0.75:
            tier = 3
        elif cand.association_confidence >= 0.75 and cand.ocr_confidence >= 0.60:
            tier = 2
        else:
            tier = 1
        role_weight = {
            "labeled_kv": 3.0,
            "component_labeled": 2.8,
            "primary_form": 2.7,
            "identity_proof": 2.6,
            "header_heuristic": 1.2,
        }.get(cand.source_role, 2.0)
        if str(cand.source.extraction_method or "").startswith("htr_qwen_roi") and len(toks_alpha) >= 2:
            role_weight += 0.20
        elif is_sub_threshold_single_tok:
            role_weight -= 0.20
        return (
            tier,
            round(role_weight * cand.association_confidence + 0.5 * cand.ocr_confidence, 4),
            round(cand.association_confidence, 4),
            round(cand.ocr_confidence, 4),
            len(cand.normalized_value),
        )

    @staticmethod
    def _select_primary_candidate(
        valid_cands: List[NameCandidate],
        cross_doc: Dict[str, Any],
    ) -> NameCandidate:
        # In multi-page form+proof packets, never allow Page 2 proof text to overwrite
        # a valid non-weak Page 1 form candidate (including Stage 2B Qwen ROI candidates
        # whose 0.74 configured fallback cap must not be treated as lower OCR probability).
        form_cands = [c for c in valid_cands if c.document_source == "form"]
        proof_cands = [c for c in valid_cands if c.document_source == "proof"]
        if form_cands:
            non_weak_form = [
                c for c in form_cands
                if "LOW_OCR_CONFIDENCE" not in c.rejection_reasons
                and "UNLABELED_HEADER_HEURISTIC" not in c.rejection_reasons
                and "MISSING_OCR_CONFIDENCE" not in c.rejection_reasons
            ]
            if non_weak_form:
                return non_weak_form[0]
            if (
                proof_cands
                and cross_doc.get("applicable")
                and cross_doc.get("status")
                in (
                    "EXACT_MATCH",
                    "EQUIVALENT_REPRESENTATION",
                    "PUNCTUATION_VARIATION",
                    "TOKEN_ORDER_MATCH",
                    "SPELLING_VARIATION",
                    "INITIAL_VARIATION",
                    "MISSING_COMPONENT_VARIATION",
                )
            ):
                if form_cands[0].ocr_confidence >= proof_cands[0].ocr_confidence:
                    return form_cands[0]
                return proof_cands[0]
            return form_cands[0]
        return valid_cands[0]

    def _validate_layer5_finalize(
        self,
        primary: NameCandidate,
        all_valid: List[NameCandidate],
        rejected: List[NameCandidate],
        cross_doc: Dict[str, Any],
        component_errors: List[str],
        doc_type: str,
        page_count: int = 1,
    ) -> CustomerNameExtractionResult:
        errors: List[str] = []
        for r in primary.rejection_reasons:
            if r not in errors:
                errors.append(r)
        for ce in component_errors:
            if ce not in errors:
                errors.append(ce)

        cross_status = cross_doc.get("status")
        if cross_status == "MATERIAL_CONFLICT":
            errors.append(
                f"CROSS_DOC_NAME_CONFLICT: '{cross_doc.get('form_candidate')}' != '{cross_doc.get('proof_candidate')}'"
            )
        elif cross_status == "SPELLING_VARIATION":
            errors.append(
                f"CROSS_DOC_SPELLING_VARIATION: '{cross_doc.get('form_candidate')}' vs '{cross_doc.get('proof_candidate')}'"
            )
        elif cross_status == "INITIAL_VARIATION":
            errors.append(
                f"CROSS_DOC_INITIAL_VARIATION: '{cross_doc.get('form_candidate')}' vs '{cross_doc.get('proof_candidate')}'"
            )
        elif cross_status == "MISSING_COMPONENT_VARIATION":
            errors.append(
                f"CROSS_DOC_MISSING_COMPONENT: '{cross_doc.get('form_candidate')}' vs '{cross_doc.get('proof_candidate')}'"
            )

        # Cross-provenance conflicts/ambiguities across available channels (OCR, Spatial KV, EGM, Parser)
        for sc in cross_doc.get("source_comparisons") or []:
            st = sc.get("status")
            if st == "MATERIAL_CONFLICT":
                msg = f"PROVENANCE_CONFLICT({sc['left_channel']} vs {sc['right_channel']}): '{sc['left_value']}' != '{sc['right_value']}'"
                if msg not in errors:
                    errors.append(msg)
            elif st in ("INITIAL_VARIATION", "SPELLING_VARIATION", "MISSING_COMPONENT_VARIATION"):
                msg = f"PROVENANCE_VARIATION({sc['left_channel']} vs {sc['right_channel']}): '{sc['left_value']}' vs '{sc['right_value']}'"
                if msg not in errors:
                    errors.append(msg)

        # In-document conflicting distinct readings
        distinct_norms: Dict[str, List[str]] = {}
        for c in all_valid:
            if c.document_source == primary.document_source:
                key = " ".join(sorted(_tokenize_name_for_compare(c.normalized_value, split_hyphens=True)))
                distinct_norms.setdefault(key, []).append(c.original_value)
        if len(distinct_norms) > 1:
            competing = [
                c for c in all_valid
                if c.document_source == primary.document_source
                and " ".join(sorted(_tokenize_name_for_compare(c.normalized_value, split_hyphens=True)))
                != " ".join(sorted(_tokenize_name_for_compare(primary.normalized_value, split_hyphens=True)))
                and c.association_confidence >= 0.78
            ]
            if competing:
                errors.append(f"CONFLICTING_IN_DOC_CANDIDATES: '{primary.original_value}' vs '{competing[0].original_value}'")

        # Enforce independent Form & Proof validation BEFORE trusting cross-doc matches (incl. word-order match)
        indep = cross_doc.get("independent_validations") or {}
        if cross_doc.get("applicable") and cross_doc.get("both_sources_independently_verified") is False:
            if "form" in indep and indep["form"]["validation_status"] != NameValidationStatus.VERIFIED.value:
                f_errs = ", ".join(indep["form"].get("errors") or []) or "insufficient_evidence"
                msg = f"FORM_SOURCE_NOT_INDEPENDENTLY_VERIFIED: {f_errs}"
                if msg not in errors:
                    errors.append(msg)
            if "proof" in indep and indep["proof"]["validation_status"] != NameValidationStatus.VERIFIED.value:
                p_errs = ", ".join(indep["proof"].get("errors") or []) or "insufficient_evidence"
                msg = f"PROOF_SOURCE_NOT_INDEPENDENTLY_VERIFIED: {p_errs}"
                if msg not in errors:
                    errors.append(msg)

        # In multi-page KYC packets, never VERIFY a single uncorroborated side merely on high OCR confidence
        if doc_type in ("airtel_caf", "kyc_document") and page_count >= 2 and not cross_doc.get("applicable"):
            if "CROSS_DOC_UNCORROBORATED_MULTI_PAGE" not in errors:
                errors.append("CROSS_DOC_UNCORROBORATED_MULTI_PAGE")

        ocr_c = max(0.0, min(1.0, float(primary.ocr_confidence)))
        assoc_c = max(0.0, min(1.0, float(primary.association_confidence)))
        # Strictly preserve Phase 3 conservative bound: validation_confidence must NEVER
        # exceed min(ocr_confidence, association_confidence), even when Form & Proof match.
        # (Removed earlier arithmetic-mean boost `(ocr_c + assoc_c) / 2.0` to prevent score
        # inflation above weaker underlying OCR/association evidence.)
        val_c = round(min(ocr_c, assoc_c), 4)

        has_material_conflict = (
            cross_status == "MATERIAL_CONFLICT"
            or bool(cross_doc.get("provenance_conflict"))
            or bool(component_errors)
        )
        if has_material_conflict:
            status = NameValidationStatus.MISMATCH
            val_c = round(min(val_c, 0.35), 4)
        elif errors or ocr_c < 0.78 or assoc_c < 0.75:
            status = NameValidationStatus.NEEDS_REVIEW
            val_c = round(min(val_c, 0.74), 4)
        else:
            status = NameValidationStatus.VERIFIED

        return CustomerNameExtractionResult(
            original_value=primary.original_value,
            normalized_value=primary.normalized_value,
            first_name=primary.first_name,
            middle_name=primary.middle_name,
            last_name=primary.last_name,
            full_name=primary.original_value,
            confidence=val_c,
            ocr_confidence=round(ocr_c, 4),
            association_confidence=round(assoc_c, 4),
            validation_confidence=val_c,
            validation_status=status,
            validation_errors=errors,
            source=primary.source,
            candidates=all_valid[:10],
            rejected_candidates=rejected[:10],
            cross_document_comparison=cross_doc,
            script_summary=detect_scripts_in_text(primary.original_value),
            needs_human_review=(status in (NameValidationStatus.NEEDS_REVIEW, NameValidationStatus.MISMATCH)),
            normalization_notes=primary.processing_history,
        )
