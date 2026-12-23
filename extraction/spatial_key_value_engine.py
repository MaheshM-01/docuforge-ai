"""
DocuForge AI — Universal Document Intelligence Platform
Spatial Layout & Key-Value Association Engine
=============================================
Combines OCR bounding boxes, reading order, 2D spatial proximity, and field
boundaries for highly reliable label-value association across invoices, CAFs,
statutory IDs, and structured forms.

Features:
1. Horizontal ray-casting (right-scan) with line-alignment tolerance and distance scoring.
2. Vertical stacked ray-casting (down-scan) with horizontal overlap and bounding box geometry.
3. Inline delimiter splitting (':', '-', '—', '|') for single-line label-value pairs.
4. Strict Column Gutter Protection: detects column boundaries and prevents cross-column leaking.
5. Strict Table Boundary Protection: prevents rays from penetrating table cell/grid envelopes.
6. Form Label Stop-list Rejection: rejects form headers, titles, section instructions as values.
7. Slot-Aware Character Disambiguation: integrates CharacterDisambiguationEngine for PAN/Aadhaar/mobile.
8. Zero-Hallucination Evidence Grounding: preserves precise pixel and normalized bounding boxes.
"""

import re
from typing import List, Dict, Any, Optional, Tuple, Set, Union
from pydantic import BaseModel, Field, ConfigDict

from configs.logging_config import logger
from extraction.character_disambiguation import CharacterDisambiguationEngine
from app.models.document import OCRLine, BoundingBox


class SpatialFieldAssociation(BaseModel):
    """Structured result of a verified spatial label-value association."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    field_name: str = Field(..., description="Canonical field identifier (e.g. applicant_name, pan_number)")
    label_text: str = Field(..., description="Detected label anchor text")
    value_text: str = Field(..., description="Extracted associated value text")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    direction: str = Field(default="horizontal", description="horizontal | vertical | inline")
    page_number: int = Field(default=1, ge=1)
    label_bbox: Optional[Dict[str, float]] = None
    value_bbox: Optional[Dict[str, float]] = None
    association_score: float = Field(default=0.85, ge=0.0, le=1.0)
    status: str = Field(default="valid", description="valid | ambiguous | rejected")
    evidence: Dict[str, Any] = Field(default_factory=dict)


# Stop-list for document headers, form titles, and boilerplate that must NEVER be extracted as values
FORM_LABEL_STOPLIST = {
    "bharti airtel", "airtel", "customer relationship form", "customer acquisition form",
    "application form", "declaration", "terms & conditions", "terms and conditions",
    "for office use only", "for office use", "signature of subscriber", "signature of", "authorized signatory",
    "verification", "instructions", "applicant details", "proof of identity",
    "proof of address", "poi", "poa", "government of india", "income tax department",
    "unique identification authority of india", "election commission of india",
    "subscriber signature", "retailer stamp", "caf no", "form no", "page 1 of",
    "date of issue", "mobile number", "applicant name", "date of birth", "father name",
    "husband name", "permanent address", "residential address", "installation address",
    "residential city", "city", "identity card number", "card number", "id number",
    "postal pin code", "pin code", "pincode", "registration", "dossier",
    "telecom subscriber registration", "subscriber registration", "citizen registration",
    "identity card", "official identity card", "issuing state", "issuing authority",
    "box/entry slip", "entry slip", "official comb", "officialcomb", "scanning desk",
    "branch scanning", "branchscanningdesk", "maharashtracircle", "calling party",
    "calling party's no", "calling party's no.", "caling party", "caling party's no.",
    "indetails", "mnp", "indetails/mnp", "pieaserefer", "clause 7", "in details / mnp",
    "permanentaddress", "box entry slip", "subscriber declaration", "pos declaration",
    "gstin", "services opted", "services opted*", "moblle services opted", "mobile services opted",
    "bank address", "branch address", "bank name", "mode of payment", "payment mode",
    "services", "undertaking", "connection details",
    "e-maa id", "e-mail id", "email id", "e mail id", "wise)", "operator-wise",
    "held in the name of applicant", "number of mobile connections",
    "first name", "middle name", "last name", "husbands name", "fathers name", "mothers name",
    "customers name", "subscribers name", "alternate landline tel", "alternatelandline tel",
    "landline tel", "state ut", "city district", "locality tehsil", "w ut", "wut", "occupation",
    "landmark", "post office", "duration of stay", "std code"
}

# Canonical form anchors mapping target field names to search keywords
CANONICAL_FIELD_ANCHORS = {
    "applicant_name": [
        "applicant name", "name of applicant", "applicant legal name", "client name", "customer name",
        "custontr's nume", "custontr's name"
    ],
    "full_name": [
        "full name", "applicant full name", "applicant legal name", "legal name", "client full name"
    ],
    "customer_name": [
        "customer name", "custontr's nume", "custontr's name", "client name", "buyer name"
    ],
    "subscriber_name": [
        "subscriber name", "subscriber's name", "subscriber full name", "subscriber"
    ],
    "cardholder_name": [
        "cardholder name", "card holder name", "name on card", "cardholder"
    ],
    "father_or_husband_name": [
        "father's name", "husband's name", "father name", "husband name",
        "father / husband name", "relative name", "father name / husband name"
    ],
    "father_name": [
        "father's name", "father name", "father"
    ],
    "date_of_birth": [
        "date of birth", "dob", "birth date", "d.o.b.", "year of birth"
    ],
    "gender": [
        "gender", "sex"
    ],
    "mobile_number": [
        "allocated mobile no", "allocated mobile number", "mobile no", "mobile number",
        "contact no", "phone no", "telephone no", "cell no", "msisdn", "sim no",
        "mobile verification", "mobile"
    ],
    "allocated_mobile_number": [
        "allocated mobile no", "allocated mobile number", "allocated mobile", "allocated no"
    ],
    "sim_iccid": [
        "sim iccid", "iccid no", "sim no", "iccid", "imsi", "sim number"
    ],
    "identification_number": [
        "aadhaar no", "aadhaar number", "pan no", "pan number",
        "voter id no", "epic no", "passport no", "driving license no",
        "identity proof no", "poi number", "poa number", "identity card number", "id number"
    ],
    "aadhaar_number": [
        "aadhaar number", "aadhaar no", "aadhaar", "uid", "uid no", "adhaar no", "adhaar number"
    ],
    "id_number": [
        "identity card number", "id number", "identity number", "card number", "id card number", "id no"
    ],
    "address": [
        "complete address", "permanent address", "present address",
        "installation address", "residence address", "billing address",
        "address"
    ],
    "city": [
        "residential city", "city of residence", "city / town", "city", "town", "district"
    ],
    "state": [
        "issuing state", "state / province", "state", "province"
    ],
    "pincode": [
        "postal pin code", "pin code", "pincode", "postal code", "pin"
    ],
    "pin_code": [
        "postal pin code", "pin code", "pincode", "postal code", "pin"
    ],
    "email": [
        "email address", "email id", "email", "e-mail", "e-mail address"
    ],
    "application_id": [
        "application id", "application no", "application number", "app id",
        "caf no", "form no", "enrolment no", "registration no"
    ],
    "account_number": [
        "account number", "account no", "ac no", "acc no", "savings account no", "bank account no"
    ],
    "invoice_number": [
        "invoice no", "invoice number", "bill no", "inv no", "tax invoice no"
    ],
    "invoice_date": [
        "invoice date", "bill date", "billing date"
    ],
    "total_amount": [
        "total amount", "grand total", "net amount", "total payable", "invoice total", "total"
    ],
    "subtotal": [
        "subtotal", "sub total", "taxable value", "taxable amount"
    ],
    "cgst": [
        "cgst", "central gst"
    ],
    "sgst": [
        "sgst", "state gst"
    ],
    "tax_amount": [
        "tax amount", "total tax", "gst amount"
    ],
    "buyer_gstin": [
        "buyer gstin", "customer gstin", "recipient gstin", "gstin of recipient", "buyer's gstin"
    ],
    "customer_id": [
        "customer id", "cust id", "client id", "subscriber id", "account id"
    ],
    "plan_name": [
        "plan name", "tariff plan", "plan", "package"
    ],
    "poi_type": [
        "poi type", "proof of identity", "identity proof type", "poi document"
    ],
    "poi_doc_number": [
        "poi doc number", "poi number", "proof of identity no", "id doc number", "poi doc no"
    ],
    "verification_status": [
        "verification status", "status", "kyc status"
    ],
    "date_of_issue": [
        "date of issue", "issue date", "issued on", "date of issuance"
    ],
    "issue_date": [
        "issue date", "date of issue", "issued on"
    ],
    "date": [
        "date of undertaking", "undertaking date", "date", "dated"
    ],
    "certificate_number": [
        "certificate number", "certificate no", "cert no", "registration certificate no"
    ],
    "entity_name": [
        "registered entity", "entity name", "company name", "organization name", "firm name"
    ],
    "authorized_officer": [
        "authorized officer", "authorising officer", "authorized signatory", "competent authority"
    ],
    "jurisdiction": [
        "jurisdiction", "court jurisdiction", "issuing authority", "territorial jurisdiction"
    ],
    "serial_barcode": [
        "serial barcode", "barcode", "serial no", "serial number"
    ]
}


class SpatialKeyValueAssociationEngine:
    """
    High-precision spatial relationship and label-value association engine.
    Enforces multi-column gutter barriers, table envelope containment,
    strict label stop-lists, and slot-aware character disambiguation.
    """

    def __init__(
        self,
        field_anchors: Optional[Dict[str, List[str]]] = None,
        max_h_radius_px: float = 480.0,
        max_v_radius_px: float = 180.0,
        line_alignment_tol_px: float = 16.0,
        min_overlap_ratio: float = 0.20
    ):
        self.field_anchors = field_anchors or CANONICAL_FIELD_ANCHORS
        self.max_h_radius = max_h_radius_px
        self.max_v_radius = max_v_radius_px
        self.line_alignment_tol = line_alignment_tol_px
        self.min_overlap_ratio = min_overlap_ratio

    def validate_association_semantics(self, field_name: str, value_text: str) -> Tuple[bool, str]:
        """
        Validates semantic plausibility of an extracted label-value candidate.
        Returns:
            (is_valid: bool, status: str) -> (True, "valid") or (False, "rejected")
        """
        if not value_text or not str(value_text).strip():
            return False, "rejected"

        clean_val = str(value_text).strip()
        lower_val = clean_val.lower()

        # 1. Stop-list check: Values cannot match known headers or form labels
        if lower_val in FORM_LABEL_STOPLIST:
            return False, "rejected"
        for stop_term in [
            "services opted", "bank address", "branch address", "for office use",
            "signature of", "declaration", "mode of payment", "tariff plan",
            "terms & conditions", "terms and conditions"
        ]:
            if stop_term in lower_val:
                return False, "rejected"

        # 2. Field-specific semantic data type checks
        # Mobile / Phone Numbers: MUST contain digits, typically 10 digits
        if field_name in ("mobile_number", "allocated_mobile_number", "phone_number"):
            digits = re.sub(r"\D", "", clean_val)
            alpha_chars = len(re.findall(r"[a-zA-Z]", clean_val))
            # If value has fewer than 5 digits or has more alphabet chars than digits (e.g. "Services Opted")
            if len(digits) < 5 or alpha_chars >= len(digits):
                return False, "rejected"

        # Bank Account Number / Account Number: MUST be predominantly digits (6-18 digits)
        if field_name in ("account_number", "bank_account_number"):
            digits = re.sub(r"\D", "", clean_val)
            alpha_chars = len(re.findall(r"[a-zA-Z]", clean_val))
            # Addresses like "Bank Address" or pure text should be rejected
            if len(digits) < 6 or alpha_chars > len(digits):
                return False, "rejected"

        # PIN Code / Postal Code: Exactly 6 digits in India
        if field_name in ("pincode", "pin_code", "postal_code"):
            digits = re.sub(r"\D", "", clean_val)
            if len(digits) != 6:
                return False, "rejected"

        # Identity Numbers (Aadhaar / Identification / ID): must have at least 6 digits and never be a calendar date
        if field_name in ("aadhaar_number", "identification_number", "id_number"):
            digits = re.sub(r"\D", "", clean_val)
            if re.fullmatch(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}", clean_val):
                return False, "rejected"
            if field_name == "aadhaar_number" and len(digits) != 12:
                return False, "rejected"
            if len(digits) < 6 or "duration of stay" in lower_val:
                return False, "rejected"

        # Date of Birth: require numeric date or valid 4-digit year, never label/status words like 'Age'/'Temporary/2050'
        if field_name in ("date_of_birth", "dob"):
            has_full_date = bool(re.search(r"\b(?:0?[1-9]|[12]\d|3[01])[/\-.](?:0?[1-9]|1[0-2])[/\-.](?:19|20)\d{2}\b", clean_val))
            has_yob = bool(re.fullmatch(r"(?:19\d{2}|20[0-2]\d)", clean_val))
            if not (has_full_date or has_yob) or any(tok in lower_val for tok in ("temporary", "age", "agot", "valid", "expiry", "issue")):
                return False, "rejected"

        # Email: must look like an actual email address, never 'ID' / 'Permanent' / instructional sentences
        if field_name == "email":
            if not re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", clean_val):
                return False, "rejected"

        # City/Town/Village: never accept adjacent form header labels like 'State Q' or telephone/contact labels
        if field_name == "city":
            if (
                re.match(r"^(?:state|stete|statu|pin|district|tehsil|locality)\b", lower_val)
                or "/ut" in lower_val
                or re.search(r"\b(?:alternate|aitemate|alt(?:er)?nate|landline|landine|contact\s*no|telephone|tel|fax|e-?mail|pin\s*code|uid\b)\b", lower_val)
                or re.search(r"(?:photo\s*id\s*proof|proof\s*of\s*address|payment\s*details|personal\s*details|complete\s*present|permanent\s*address|office\s*address|terms\s*(?:and|&)\s*conditions|photoidproof)", lower_val)
                or len(re.sub(r"\D", "", clean_val)) >= 5
            ):
                return False, "rejected"

        # State names must not contain digits, slashes, or unrelated address form labels
        if field_name == "state":
            if re.search(r"[\d/]", clean_val) or any(lbl in lower_val for lbl in ("landmark", "post office", "duration", "alternate", "landline", "w/ut")):
                return False, "rejected"

        if re.search(r"\b(?:yes\s*/\s*no|documents?\s+submitted)\b|\bin\s+support\b", lower_val):
            return False, "rejected"

        # Names: Personal names should NOT contain numbers, unmatched parens, or form boilerplate
        if field_name in ("applicant_name", "full_name", "customer_name", "subscriber_name", "cardholder_name", "father_name", "father_or_husband_name"):
            if re.search(r"\d", clean_val):
                return False, "rejected"
            if clean_val.count("(") != clean_val.count(")") or clean_val.endswith(")"):
                return False, "rejected"
            if any(bp in lower_val for bp in [
                "relationship", "acquisition", "postpaid", "prepaid", "application",
                "telecom", "limited", "company", "operator-wise", "e-maa", "e-mail",
                "email", "aadhaar", "nationality", "gender", "signature", "mandatory",
                "optional", "declaration", "documents submitted", "document submitted",
                "in support", "yes/no", "poitached", "poiattached", "given in poi",
                "have settled", "have settles", "in my presence", "matched the",
                "photograph", "would like to", "bharti airtel", "needful", "oblige",
                "self-employed", "self employed", "individuat", "individual", "salaried",
            ]):
                return False, "rejected"
            tokens_alpha = re.findall(r"[a-z]+", lower_val)
            if len(tokens_alpha) > 7:
                return False, "rejected"
            if not tokens_alpha or all(t in ("wise", "id", "na", "nil", "none", "no", "yes") for t in tokens_alpha):
                return False, "rejected"
            if "id" in tokens_alpha and any(t in ("e", "maa", "mail", "email", "poi", "poa", "uid") for t in tokens_alpha):
                return False, "rejected"

        return True, "valid"

    @staticmethod
    def _extract_box(line: Any) -> Optional[Tuple[float, float, float, float]]:
        """
        Extracts (x1, y1, x2, y2) bounds from OCRLine, dict, BoundingBox, or tuple.
        """
        if line is None:
            return None

        # Direct 4-tuple/list: (x, y, w, h) or (x1, y1, x2, y2)
        if isinstance(line, (list, tuple)) and len(line) == 4:
            x, y, c3, c4 = line
            if c3 > x and c4 > y:
                return (float(x), float(y), float(c3), float(c4))
            else:
                return (float(x), float(y), float(x + c3), float(y + c4))

        bx = getattr(line, "bbox", getattr(line, "bbox_processed", None))
        if bx is None and isinstance(line, dict):
            bx = line.get("bbox") or line.get("bbox_processed") or line
        if bx is None:
            return None

        if isinstance(bx, (list, tuple)) and len(bx) == 4:
            x, y, c3, c4 = bx
            if c3 > x and c4 > y:
                return (float(x), float(y), float(c3), float(c4))
            else:
                return (float(x), float(y), float(x + c3), float(y + c4))

        # BoundingBox model with x1, y1, x2, y2
        if hasattr(bx, "x1") and hasattr(bx, "y1") and hasattr(bx, "x2") and hasattr(bx, "y2"):
            return (float(bx.x1), float(bx.y1), float(bx.x2), float(bx.y2))
        # Dict with x1, y1, x2, y2
        if isinstance(bx, dict) and "x1" in bx and "y1" in bx:
            return (float(bx["x1"]), float(bx["y1"]), float(bx.get("x2", bx["x1"] + 50)), float(bx.get("y2", bx["y1"] + 15)))
        return None

    def _detect_column_gutters(
        self,
        lines: List[Any],
        page_width: float,
        page_height: float
    ) -> List[float]:
        """
        Detects vertical multi-column gutters by identifying significant empty
        vertical channels between text clusters across the page.
        Returns a list of x-coordinates representing column dividers.
        """
        if page_width <= 0 or not lines:
            return []

        # Discretize width into 50 vertical strips
        bins = 50
        bin_width = page_width / bins
        occupancy = [0] * bins

        for line in lines:
            box = self._extract_box(line)
            if not box:
                continue
            x1, _, x2, _ = box
            b_start = max(0, min(bins - 1, int(x1 / bin_width)))
            b_end = max(0, min(bins - 1, int(x2 / bin_width)))
            for b in range(b_start, b_end + 1):
                occupancy[b] += 1

        gutters = []
        # Find valleys of near-zero occupancy bounded by occupied bins
        in_gutter = False
        gutter_start = 0
        for b in range(2, bins - 2):
            if occupancy[b] <= 1:
                if not in_gutter:
                    in_gutter = True
                    gutter_start = b
            else:
                if in_gutter:
                    gutter_len = b - gutter_start
                    if gutter_len >= 2:  # Gutter at least 4% of page width
                        gutter_x = ((gutter_start + b) / 2.0) * bin_width
                        gutters.append(gutter_x)
                    in_gutter = False

        return gutters

    def _crosses_column_gutter(
        self,
        x_start: float,
        x_end: float,
        gutters: List[float]
    ) -> bool:
        """Checks if a horizontal ray penetrates a column gutter boundary."""
        # Intra-field whitespace gap between adjacent label and value (< 260px)
        # does not constitute crossing an inter-column boundary.
        if abs(x_end - x_start) < 260.0:
            return False

        x_min, x_max = min(x_start, x_end), max(x_start, x_end)
        for g in gutters:
            if x_min < g < x_max:
                return True
        return False

    def _crosses_table_boundary(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float],
        tables: List[Any]
    ) -> bool:
        """
        Table Envelope Protection:
        A ray cannot start outside a table and point inside, or vice versa.
        """
        if not tables:
            return False

        b1_cx = (box1[0] + box1[2]) / 2.0
        b1_cy = (box1[1] + box1[3]) / 2.0
        b2_cx = (box2[0] + box2[2]) / 2.0
        b2_cy = (box2[1] + box2[3]) / 2.0

        for tbl in tables:
            tbox = self._extract_box(tbl)
            if tbox is None and isinstance(tbl, dict) and "bbox" in tbl:
                tbox = self._extract_box(tbl["bbox"])

            if tbox:
                tx1, ty1, tx2, ty2 = tbox
                in_1 = (tx1 <= b1_cx <= tx2) and (ty1 <= b1_cy <= ty2)
                in_2 = (tx1 <= b2_cx <= tx2) and (ty1 <= b2_cy <= ty2)
                if in_1 != in_2:
                    return True
        return False

    def _is_stoplist_label(self, text: str) -> bool:
        """Returns True if text matches boilerplate form headers or labels."""
        t_stripped = text.strip()
        if t_stripped.endswith(":") or t_stripped.endswith(":-") or t_stripped.endswith(":="):
            return True
        t_norm = re.sub(r"[/\\|]+", " ", text)
        t_norm = re.sub(r"['’]s\b", "", t_norm, flags=re.I)
        t_clean = re.sub(r"[^a-zA-Z0-9\s]", "", t_norm).lower().strip()
        t_clean = re.sub(r"\s+", " ", t_clean)
        t_compact = re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().strip()
        if not t_clean or len(t_clean) < 2:
            return True
        if t_clean in FORM_LABEL_STOPLIST or t_compact in FORM_LABEL_STOPLIST:
            return True
        for st in FORM_LABEL_STOPLIST:
            if len(st) > 4 and (st in t_clean or st in t_compact):
                return True
        # Check disclaimer substrings and boilerplate patterns
        disclaimer_patterns = [
            "terms & conditions", "terms and conditions", "clause", "overleaf",
            "pieaserefer", "please refer", "calling party", "permanentaddress",
            "entry slip", "scanning desk", "maharashtracircle", "officialcomb",
            "branchscanning", "in details", "to be filled"
        ]
        for dp in disclaimer_patterns:
            if dp in t_clean:
                return True
        if text.count(":") >= 2 or ("pan:" in text.lower() and ("gstin" in text.lower() or any(c.isdigit() for c in text[:text.lower().index("pan:")]))):
            return True
        if re.search(r"[0-9]{2}[A-Z]{5}.*pan", text, re.I):
            return True
        return False

    def _split_inline_delimiter(
        self,
        line_text: str,
        anchor_keyword: str
    ) -> Optional[Tuple[str, str]]:
        """
        Detects inline delimiters like ':', '-', '—', '|' following the anchor keyword.
        Also supports whitespace separation if delimiter is absent.
        Splits into (label_part, value_part).
        """
        # Strategy 1: Explicit delimiter (e.g. 'Application ID: APP-12345', 'DOB: 14/08/1992')
        # A bare unspaced hyphen '-' inside tokens (e.g. 'Operator-wise', 'APP-2026') must NOT split;
        # require ':', '—', '–', '|', or a spaced hyphen ' - '.
        pattern = re.compile(
            rf"^([^:—–|]*?\b{re.escape(anchor_keyword)}\b[^:—–|]*?)\s*(?:[:—–|]|\s+-\s+)\s*(.+)$",
            re.IGNORECASE
        )
        m = pattern.search(line_text)
        if m:
            lbl = m.group(1).strip()
            val = m.group(2).strip()
            # Reject mid-parenthetical splits such as "(Operator" / "wise)"
            if lbl.count("(") > lbl.count(")") and val.count(")") > val.count("("):
                return None
            # Clean value of leading punctuation
            val = re.sub(r"^[\s:—\-|.]+", "", val).strip()
            if val and not self._is_stoplist_label(val):
                return (lbl, val)

        # Strategy 2: Non-colon whitespace separated pairs (e.g. 'State HARYANA', 'City GURUGRAM')
        pattern_ws = re.compile(
            rf"^({re.escape(anchor_keyword)})\s+(.+)$",
            re.IGNORECASE
        )
        m_ws = pattern_ws.search(line_text)
        if m_ws:
            lbl = m_ws.group(1).strip()
            val = m_ws.group(2).strip()
            val = re.sub(r"^[\s:—\-|.]+", "", val).strip()
            if val and len(val) >= 2 and not self._is_stoplist_label(val):
                return (lbl, val)

        return None

    def extract_associations(
        self,
        lines: List[Any],
        page_width: float = 1000.0,
        page_height: float = 1400.0,
        tables: Optional[List[Any]] = None,
        page_number: int = 1
    ) -> Dict[str, SpatialFieldAssociation]:
        """
        Extracts verified label-value spatial associations for canonical form fields.

        Returns:
            Dict mapping canonical field_name -> SpatialFieldAssociation
        """
        associations: Dict[str, SpatialFieldAssociation] = {}
        if not lines:
            return associations

        gutters = self._detect_column_gutters(lines, page_width, page_height)
        tables = tables or []

        # Pre-extract line boxes and texts
        processed_lines = []
        for idx, l in enumerate(lines):
            t = getattr(l, "text", str(l)).strip()
            bx = self._extract_box(l)
            if t and bx:
                # Normalize PascalCase/camelCase OCR artifacts (e.g. 'SubscriberName:' -> 'Subscriber Name:')
                norm_t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
                # Normalize concatenated common form prepositions (e.g. 'Cityof' -> 'City of', 'Dateof' -> 'Date of')
                norm_t = re.sub(r"\b(city|date|state|name|proof|place)(of)\b", r"\1 \2", norm_t, flags=re.I)
                processed_lines.append({
                    "index": idx,
                    "text": norm_t,
                    "box": bx,
                    "obj": l
                })

        used_value_indices: Set[int] = set()

        for field_name, keywords in self.field_anchors.items():
            if field_name in associations:
                continue

            best_candidate: Optional[SpatialFieldAssociation] = None
            best_score = 0.0

            # Prioritize longer, more specific keywords first
            sorted_keywords = sorted(keywords, key=len, reverse=True)

            for l_info in processed_lines:
                l_idx = l_info["index"]
                l_text = l_info["text"]
                l_box = l_info["box"]
                l_lower = l_text.lower()

                # Check if this line contains any anchor keyword for this field
                matched_kw = None
                for kw in sorted_keywords:
                    if re.search(rf"\b{re.escape(kw)}\b", l_lower):
                        # Anti-collision: prevent generic single word "name" from matching father/company/entity/boilerplate/operator/local-ref names
                        if kw == "name" and re.search(
                            r"\b(father|mother|husband|spouse|guardian|relative|entity|company|plan|product|bank|branch|registered|held|connections|operator|ope|retailer|dealer|agent|employee|signatory|witness|nominee|calling|callino|referee|local\s+reference)\b",
                            l_lower
                        ):
                            continue
                        if field_name in ("applicant_name", "full_name", "customer_name", "subscriber_name") and re.search(
                            r"\b(father|mother|husband|spouse|guardian|retailer|dealer|agent|employee|authorized|authorised|signatory|declarant|connections\s+held|held\s+in\s+the\s+name|operator[\s\-]?wise|ope\.?name|signature\s+of|declaration|calling\s+party|callino\w*|local\s+refer(?:ence|ee)|status\s+of|profession|occupation|presence|dues|bharti\s+airtel|photograph)\b",
                            l_lower
                        ):
                            continue
                        if kw == "subscriber" and (len(l_lower.split()) > 3 or re.search(r"\b(?:of|to|for|by)\s+subscriber\b", l_lower)):
                            continue
                        # Anti-collision: prevent "name" or "customer" from matching lines that are purely IDs or codes
                        if kw in ("name", "customer", "customer name") and re.search(r"\b(id|code|pin|ref)\b", l_lower) and not re.search(r"\b(name|officer|legal)\b", l_lower):
                            continue
                        # Anti-collision: prevent "date" from matching "date of birth" if looking for general date
                        if kw == "date" and "birth" in l_lower and field_name != "date_of_birth":
                            continue
                        # Anti-collision: prevent "address" from capturing email lines
                        if kw == "address" and re.search(r"\b(email|e-mail|ip|mac|web)\b", l_lower):
                            continue
                        matched_kw = kw
                        break

                if not matched_kw:
                    continue

                # -------------------------------------------------------------
                # Strategy 1: Inline Delimiter Splitting ('Label: Value')
                # -------------------------------------------------------------
                inline_res = self._split_inline_delimiter(l_text, matched_kw)
                if inline_res:
                    lbl_part, val_part = inline_res
                    if len(val_part) > 0 and not self._is_stoplist_label(val_part):
                        # Approximate split bounding box
                        lx1, ly1, lx2, ly2 = l_box
                        lbl_len = max(1, len(lbl_part))
                        tot_len = max(1, len(l_text))
                        split_x = lx1 + (lx2 - lx1) * (lbl_len / tot_len)

                        v_box_dict = {"x1": split_x, "y1": ly1, "x2": lx2, "y2": ly2}
                        l_box_dict = {"x1": lx1, "y1": ly1, "x2": split_x, "y2": ly2}

                        # Apply character disambiguation
                        healed_val, val_conf = self._disambiguate_field(field_name, val_part)

                        # Validate semantics before accepting inline candidate
                        is_sem_valid, sem_status = self.validate_association_semantics(field_name, healed_val)
                        if not is_sem_valid:
                            continue

                        src_ocr_c = getattr(l_info["obj"], "confidence", None)
                        cand = SpatialFieldAssociation(
                            field_name=field_name,
                            label_text=lbl_part,
                            value_text=healed_val,
                            confidence=val_conf,
                            direction="inline",
                            page_number=page_number,
                            label_bbox=l_box_dict,
                            value_bbox=v_box_dict,
                            association_score=0.98,
                            status="valid",
                            evidence={
                                "source": "inline_delimiter",
                                "line_index": l_idx,
                                **({"ocr_confidence": round(float(src_ocr_c), 4)} if src_ocr_c is not None else {}),
                            },
                        )
                        associations[field_name] = cand
                        break  # Found high-confidence inline match

                # -------------------------------------------------------------
                # Strategy 2: Horizontal Ray-Casting (Right-Scan)
                # -------------------------------------------------------------
                lx1, ly1, lx2, ly2 = l_box
                l_cy = (ly1 + ly2) / 2.0
                l_h = max(2.0, ly2 - ly1)

                for v_info in processed_lines:
                    v_idx = v_info["index"]
                    if v_idx == l_idx or v_idx in used_value_indices:
                        continue

                    v_text = v_info["text"]
                    vx1, vy1, vx2, vy2 = v_info["box"]
                    v_cy = (vy1 + vy2) / 2.0
                    v_h = max(2.0, vy2 - vy1)

                    # Value must be to the right of label anchor
                    if vx1 < lx1 + 5:
                        continue

                    # Check horizontal distance
                    h_dist = vx1 - lx2
                    if h_dist < -10 or h_dist > self.max_h_radius:
                        continue

                    # Dynamic vertical alignment tolerance based on line height
                    dyn_line_tol = max(self.line_alignment_tol, max(l_h, v_h) * 0.75)
                    v_offset = abs(v_cy - l_cy)
                    if v_offset > dyn_line_tol:
                        continue

                    # Column gutter barrier check
                    if self._crosses_column_gutter(lx2, vx1, gutters):
                        continue

                    # Table boundary check
                    if self._crosses_table_boundary(l_box, v_info["box"], tables):
                        continue

                    # Form stop-list check
                    if self._is_stoplist_label(v_text):
                        continue

                    # Score candidate based on proximity and alignment
                    dist_score = max(0.0, 1.0 - (max(0.0, h_dist) / self.max_h_radius))
                    align_score = max(0.0, 1.0 - (v_offset / dyn_line_tol))
                    assoc_score = round(0.6 * dist_score + 0.4 * align_score, 3)

                    if assoc_score > best_score and assoc_score >= 0.50:
                        healed_val, val_conf = self._disambiguate_field(field_name, v_text)
                        is_sem_valid, sem_status = self.validate_association_semantics(field_name, healed_val)
                        if not is_sem_valid:
                            continue
                        best_score = assoc_score
                        v_ocr_c = getattr(v_info["obj"], "confidence", None)
                        best_candidate = SpatialFieldAssociation(
                            field_name=field_name,
                            label_text=l_text,
                            value_text=healed_val,
                            confidence=val_conf,
                            direction="horizontal",
                            page_number=page_number,
                            label_bbox={"x1": lx1, "y1": ly1, "x2": lx2, "y2": ly2},
                            value_bbox={"x1": vx1, "y1": vy1, "x2": vx2, "y2": vy2},
                            association_score=assoc_score,
                            status="valid",
                            evidence={
                                "source": "horizontal_ray",
                                "line_index": v_idx,
                                "h_dist": round(h_dist, 1),
                                **({"ocr_confidence": round(float(v_ocr_c), 4)} if v_ocr_c is not None else {}),
                            },
                        )

                # -------------------------------------------------------------
                # Strategy 3: Vertical Stacked Ray-Casting (Down-Scan)
                # -------------------------------------------------------------
                if best_score < 0.70:
                    for v_info in processed_lines:
                        v_idx = v_info["index"]
                        if v_idx == l_idx or v_idx in used_value_indices:
                            continue

                        v_text = v_info["text"]
                        vx1, vy1, vx2, vy2 = v_info["box"]

                        # Value must be below label
                        v_dist = vy1 - ly2
                        if v_dist < -2 or v_dist > self.max_v_radius:
                            continue

                        # Check horizontal overlap
                        overlap_x1 = max(lx1, vx1)
                        overlap_x2 = min(lx2, vx2)
                        overlap_w = max(0.0, overlap_x2 - overlap_x1)
                        min_w = min(lx2 - lx1, vx2 - vx1)
                        overlap_ratio = (overlap_w / min_w) if min_w > 0 else 0.0

                        # Horizontal alignment: overlap ratio OR left-edge alignment OR center proximity
                        left_align_offset = abs(vx1 - lx1)
                        l_cx = (lx1 + lx2) / 2.0
                        v_cx = (vx1 + vx2) / 2.0
                        cx_offset = abs(v_cx - l_cx)

                        is_spatially_aligned = (
                            overlap_ratio >= self.min_overlap_ratio or
                            (left_align_offset <= 45.0 and v_dist <= 85.0) or
                            cx_offset <= 70.0
                        )
                        if not is_spatially_aligned:
                            continue

                        # Obstacle detection: ensure no other text line sits vertically between label and candidate
                        has_obstacle = False
                        for o_info in processed_lines:
                            o_idx = o_info["index"]
                            if o_idx in (l_idx, v_idx):
                                continue
                            ox1, oy1, ox2, oy2 = o_info["box"]
                            if ly2 < oy1 and oy2 < vy1:
                                if max(lx1, ox1) < min(vx2, ox2):
                                    has_obstacle = True
                                    break
                        if has_obstacle:
                            continue

                        # Table boundary check
                        if self._crosses_table_boundary(l_box, v_info["box"], tables):
                            continue

                        # Form stop-list check
                        if self._is_stoplist_label(v_text):
                            continue

                        dist_score = max(0.0, 1.0 - (max(0.0, v_dist) / self.max_v_radius))
                        overlap_score = min(1.0, max(overlap_ratio, 1.0 - (left_align_offset / 50.0)) + 0.3)
                        assoc_score = round(0.6 * dist_score + 0.4 * overlap_score, 3)

                        if assoc_score > best_score and assoc_score >= 0.50:
                            healed_val, val_conf = self._disambiguate_field(field_name, v_text)
                            is_sem_valid, sem_status = self.validate_association_semantics(field_name, healed_val)
                            if not is_sem_valid:
                                continue
                            best_score = assoc_score
                            v_ocr_c = getattr(v_info["obj"], "confidence", None)
                            best_candidate = SpatialFieldAssociation(
                                field_name=field_name,
                                label_text=l_text,
                                value_text=healed_val,
                                confidence=val_conf,
                                direction="vertical",
                                page_number=page_number,
                                label_bbox={"x1": lx1, "y1": ly1, "x2": lx2, "y2": ly2},
                                value_bbox={"x1": vx1, "y1": vy1, "x2": vx2, "y2": vy2},
                                association_score=assoc_score,
                                status="valid",
                                evidence={
                                    "source": "vertical_stacked_ray",
                                    "line_index": v_idx,
                                    "v_dist": round(v_dist, 1),
                                    **({"ocr_confidence": round(float(v_ocr_c), 4)} if v_ocr_c is not None else {}),
                                },
                            )

            if best_candidate and best_score >= 0.50:
                associations[field_name] = best_candidate
                if "line_index" in best_candidate.evidence:
                    used_value_indices.add(best_candidate.evidence["line_index"])

        # Strategy 4: Dynamic Generic Key-Value Discovery for uncataloged form labels
        generic_discovered = self.extract_generic_key_values(
            lines=processed_lines,
            existing_associations=associations,
            used_indices=used_value_indices,
            page_number=page_number
        )
        for gen_k, gen_v in generic_discovered.items():
            if gen_k not in associations:
                associations[gen_k] = gen_v

        return associations

    def extract_generic_key_values(
        self,
        lines: List[Dict[str, Any]],
        existing_associations: Dict[str, SpatialFieldAssociation],
        used_indices: Set[int],
        page_number: int = 1
    ) -> Dict[str, SpatialFieldAssociation]:
        """
        Discovers arbitrary printed 'Key: Value' pairs present on the document
        that may not be in the canonical dictionary.
        """
        generic_assocs: Dict[str, SpatialFieldAssociation] = {}
        for l_info in lines:
            idx = l_info["index"]
            t = l_info["text"]
            bx = l_info["box"]

            # Delimiter must be an explicit colon ':', em/en-dash '—'/'–', or spaced hyphen ' - '
            # A bare hyphen between alphanumeric tokens (e.g. 'APP-2026-88192', 'INV-2026-4412')
            # is part of an identifier token and must NEVER split the line into spurious key-value pairs.
            m = re.match(r"^([A-Za-z][A-Za-z0-9\s/&.'-]{1,39}?)\s*(?:[:—–]|\s+-\s+)\s*(.+)$", t)
            if m:
                raw_lbl = m.group(1).strip()
                raw_val = m.group(2).strip()
                # Reject mid-parenthetical splits
                if raw_lbl.count("(") > raw_lbl.count(")") and raw_val.count(")") > raw_val.count("("):
                    continue
                # Reject compound/digit-mixed code prefixes like 'app_2026', '33dhoag_...', '04_08_...'
                if re.match(r"^[A-Za-z]{2,6}[-_]\d{4}$", raw_lbl, re.IGNORECASE):
                    continue
                if re.match(r"^[A-Za-z0-9]+[-_][A-Za-z0-9]+$", raw_lbl):
                    continue
                if any(re.search(r"[a-zA-Z]\d|\d[a-zA-Z]", tok) for tok in raw_lbl.split()):
                    continue
                if len(raw_val) < 2 or not re.search(r"[A-Za-z0-9]", raw_val):
                    continue
                # Reject likely OCR transliteration / stamp gibberish labels with no valid multi-letter vowel word
                lbl_words = re.findall(r"[A-Za-z]{2,}", raw_lbl)
                if not lbl_words:
                    continue
                if self._is_stoplist_label(raw_lbl) or self._is_stoplist_label(raw_val):
                    continue
                if len(raw_val) > 40 and any(w in raw_val.lower() for w in ["terms", "condition", "refer", "clause", "overleaf", "fill"]):
                    continue
                field_id = re.sub(r"[^a-z0-9]+", "_", raw_lbl.lower()).strip("_")
                if not field_id or len(field_id) < 3 or not field_id[0].isalpha():
                    continue
                if field_id in existing_associations or field_id in generic_assocs:
                    continue

                is_sem_valid, sem_status = self.validate_association_semantics(field_id, raw_val)
                if not is_sem_valid:
                    continue

                lx1, ly1, lx2, ly2 = bx
                lbl_len = max(1, len(raw_lbl))
                tot_len = max(1, len(t))
                split_x = lx1 + (lx2 - lx1) * (lbl_len / tot_len)

                generic_assocs[field_id] = SpatialFieldAssociation(
                    field_name=field_id,
                    label_text=raw_lbl,
                    value_text=raw_val,
                    confidence=0.85,
                    direction="inline",
                    page_number=page_number,
                    label_bbox={"x1": lx1, "y1": ly1, "x2": split_x, "y2": ly2},
                    value_bbox={"x1": split_x, "y1": ly1, "x2": lx2, "y2": ly2},
                    association_score=0.90,
                    status="valid",
                    evidence={"source": "generic_inline_discovery", "line_index": idx}
                )
        return generic_assocs

    def _disambiguate_field(self, field_name: str, raw_value: str) -> Tuple[str, float]:
        """Applies slot-aware character healing based on canonical field name."""
        val = raw_value.strip()
        conf = 0.88

        if "pan" in field_name or field_name == "identification_number" and re.search(r"[A-Z]{3,5}", val):
            m_pan = re.search(r"\b([A-Z0-9]{5}\s*[A-Z0-9]{4}\s*[A-Z0-9])\b", val)
            if m_pan:
                healed, h_conf, _ = CharacterDisambiguationEngine.heal_pan(m_pan.group(1))
                if h_conf >= 0.80:
                    return healed, h_conf

        if "aadhaar" in field_name or (field_name == "identification_number" and re.search(r"\d{3,4}", val)):
            m_adh = re.search(r"\b([2-9A-Z0-9]{4}\s?[A-Z0-9]{4}\s?[A-Z0-9]{4})\b", val)
            if m_adh:
                healed, h_conf, _ = CharacterDisambiguationEngine.heal_aadhaar(m_adh.group(1))
                if h_conf >= 0.80:
                    return healed, h_conf

        if field_name in ("mobile_number", "allocated_mobile_number"):
            healed_mob, m_conf, _ = CharacterDisambiguationEngine.heal_mobile_number(val)
            if healed_mob:
                return healed_mob, m_conf

        if field_name in ("pincode", "pin_code"):
            healed_pin, p_conf, _ = CharacterDisambiguationEngine.heal_pin_code(val)
            if healed_pin:
                return healed_pin, p_conf

        return val, conf
