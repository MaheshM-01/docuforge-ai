"""
DocuForge AI - Advanced NLP & 2D Geometric Key-Value Extraction Subsystem
Provides domain pattern extraction, ISO 7064 Mod 11,10 GSTIN checksum validation, and 2D spatial raycasting.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from app.config import settings
from app.models.document import BoundingBox, OCRLine, ExtractedEntity, KeyValueAssociation


class DocumentNLPEngine:
    # 1. GSTIN Pattern: 2-digit state code + 10-char PAN + 1 entity + 1 'Z' + 1 checksum
    GSTIN_REGEX = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b")

    # 2. PAN Pattern: 5 letters + 4 digits + 1 letter
    PAN_REGEX = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z]{1})\b")

    # 3. Currency / INR Amounts
    AMOUNT_REGEX = re.compile(
        r"(?:(?:Rs\.?|INR|\u20b9)\s*([0-9]{1,3}(?:[,\s][0-9]{2,3})*(?:\.[0-9]{1,2})?))|"
        r"(?:\b([0-9]{1,3}(?:,[0-9]{2,3})+(?:\.[0-9]{1,2})?)\s*(?:/\-|only)?\b)",
        re.IGNORECASE
    )

    # 4. Dates: DD/MM/YYYY, DD-MM-YYYY, DD Mon YYYY
    DATE_REGEX = re.compile(
        r"\b(\d{1,2}[/\-.](?:[0-1]?\d)[/\-.]\d{2,4})\b|"
        r"\b(\d{1,2}[\-\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\-\s,]\s*\d{2,4})\b",
        re.IGNORECASE
    )

    # 5. Invoice Number
    INVOICE_NUM_REGEX = re.compile(
        r"(?:Invoice|Inv|Bill|Ref)\s*(?:No|Number|#|Num)?[.:\s]*([A-Z0-9\-/]{3,25})",
        re.IGNORECASE
    )

    # 6. HSN / SAC Code
    HSN_REGEX = re.compile(r"\b(?:HSN|SAC)[:\s]*([0-9]{4,8})\b", re.IGNORECASE)

    # 7. IFSC Code
    IFSC_REGEX = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")

    # 8. Phone / Mobile
    PHONE_REGEX = re.compile(r"(?:\+91[\-\s]?)?\b([6-9]\d{4}[\s\-]?\d{5})\b")

    # 9. Email
    EMAIL_REGEX = re.compile(r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")

    # Key Labels for 2D Spatial Raycasting
    KEY_LABELS = {
        "invoice_number": ["invoice no", "inv no", "invoice #", "bill no", "invoice number"],
        "invoice_date": ["invoice date", "date", "bill date", "dated"],
        "due_date": ["due date", "payment due", "pay by"],
        "gstin": ["gstin", "gst no", "gstin/uin", "tax id"],
        "pan": ["pan no", "pan", "permanent account number"],
        "total_amount": ["total amount", "grand total", "net amount", "total", "invoice total", "balance due"],
        "subtotal": ["sub total", "taxable amount", "subtotal"],
        "tax_amount": ["total tax", "gst amount", "igst", "cgst + sgst", "tax total"],
        "po_number": ["po no", "purchase order", "p.o.#", "po number"],
        "buyer_name": ["billed to", "bill to", "customer", "buyer", "consignee"],
        "seller_name": ["sold by", "seller", "from", "vendor", "supplier"]
    }

    def extract_entities(self, lines: List[OCRLine]) -> List[ExtractedEntity]:
        entities: List[ExtractedEntity] = []

        for line in lines:
            text = line.text
            # 1. GSTIN
            for m in self.GSTIN_REGEX.finditer(text):
                gstin_val = m.group(1).upper()
                is_valid, reason = self.validate_gstin_checksum(gstin_val)
                entities.append(ExtractedEntity(
                    entity_type="gstin",
                    value=gstin_val,
                    normalized=gstin_val,
                    confidence=line.confidence,
                    source_text=text,
                    source_line_idx=line.line_index,
                    page=line.page,
                    bbox=line.bbox,
                    validation_status="valid" if is_valid else "warning",
                    validation_error=None if is_valid else reason
                ))

            # 2. PAN
            for m in self.PAN_REGEX.finditer(text):
                pan_val = m.group(1).upper()
                # Exclude if it is part of an already extracted GSTIN
                if any(pan_val in e.value for e in entities if e.entity_type == "gstin"):
                    continue
                entities.append(ExtractedEntity(
                    entity_type="pan",
                    value=pan_val,
                    normalized=pan_val,
                    confidence=line.confidence,
                    source_text=text,
                    source_line_idx=line.line_index,
                    page=line.page,
                    bbox=line.bbox
                ))

            # 3. Dates
            for m in self.DATE_REGEX.finditer(text):
                date_str = m.group(1) or m.group(2)
                if date_str:
                    entities.append(ExtractedEntity(
                        entity_type="date",
                        value=date_str.strip(),
                        normalized=self._normalize_date(date_str.strip()),
                        confidence=line.confidence,
                        source_text=text,
                        source_line_idx=line.line_index,
                        page=line.page,
                        bbox=line.bbox
                    ))

            # 4. Amounts
            for m in self.AMOUNT_REGEX.finditer(text):
                amt_str = m.group(1) or m.group(2)
                if amt_str:
                    clean_amt = re.sub(r"[,\s]", "", amt_str)
                    try:
                        normalized_amt = f"{float(clean_amt):.2f}"
                        entities.append(ExtractedEntity(
                            entity_type="amount",
                            value=amt_str.strip(),
                            normalized=normalized_amt,
                            confidence=line.confidence,
                            source_text=text,
                            source_line_idx=line.line_index,
                            page=line.page,
                            bbox=line.bbox
                        ))
                    except ValueError:
                        pass

            # 5. HSN/SAC
            for m in self.HSN_REGEX.finditer(text):
                entities.append(ExtractedEntity(
                    entity_type="hsn_sac",
                    value=m.group(1),
                    normalized=m.group(1),
                    confidence=line.confidence,
                    source_text=text,
                    source_line_idx=line.line_index,
                    page=line.page,
                    bbox=line.bbox
                ))

            # 6. IFSC
            for m in self.IFSC_REGEX.finditer(text):
                entities.append(ExtractedEntity(
                    entity_type="ifsc",
                    value=m.group(1).upper(),
                    normalized=m.group(1).upper(),
                    confidence=line.confidence,
                    source_text=text,
                    source_line_idx=line.line_index,
                    page=line.page,
                    bbox=line.bbox
                ))

        return entities

    def extract_spatial_key_values(self, lines: List[OCRLine]) -> List[KeyValueAssociation]:
        """
        2D Geometric Raycasting:
        Finds key labels and searches for their matching values:
        1. Horizontally to the right within `KV_MAX_HORIZONTAL_DISTANCE` and vertical tolerance.
        2. Vertically downwards directly below the label within `KV_MAX_VERTICAL_DISTANCE`.
        """
        associations: List[KeyValueAssociation] = []
        if len(lines) < 2:
            return associations

        for label_line in lines:
            clean_label = label_line.text.lower().strip().rstrip(":")
            # Check if this line functions as a recognized label
            matched_key = None
            for key, patterns in self.KEY_LABELS.items():
                if any(clean_label == p or clean_label.startswith(p + ":") or clean_label.startswith(p + " ") for p in patterns):
                    matched_key = key
                    break

            if not matched_key:
                continue

            # Case A: Label and Value are already on the SAME line (e.g. "Invoice No: INV-2026-901")
            if ":" in label_line.text:
                parts = label_line.text.split(":", 1)
                if len(parts) == 2 and len(parts[1].strip()) > 0:
                    associations.append(KeyValueAssociation(
                        label_text=parts[0].strip(),
                        value_text=parts[1].strip(),
                        label_bbox=label_line.bbox,
                        value_bbox=label_line.bbox,
                        page=label_line.page,
                        confidence=label_line.confidence,
                        geometric_relation="inline"
                    ))
                    continue

            # Case B: Spatial Raycast Horizontally Right
            best_candidate = None
            min_dist = float("inf")
            relation = "horizontal_right"

            for candidate in lines:
                if candidate.line_index == label_line.line_index or candidate.page != label_line.page:
                    continue

                # Check horizontal right
                is_to_right = candidate.bbox.x1 >= label_line.bbox.x2 - 5.0
                h_dist = candidate.bbox.x1 - label_line.bbox.x2
                v_diff = abs(candidate.bbox.center[1] - label_line.bbox.center[1])

                if is_to_right and h_dist <= settings.KV_MAX_HORIZONTAL_DISTANCE and v_diff <= settings.KV_LINE_HEIGHT_TOLERANCE:
                    if h_dist < min_dist:
                        min_dist = h_dist
                        best_candidate = candidate
                        relation = "horizontal_right"

            # Case C: Spatial Raycast Vertically Downwards (if no right match found)
            if best_candidate is None:
                min_v_dist = float("inf")
                for candidate in lines:
                    if candidate.line_index == label_line.line_index or candidate.page != label_line.page:
                        continue

                    is_below = candidate.bbox.y1 >= label_line.bbox.y2 - 2.0
                    v_dist = candidate.bbox.y1 - label_line.bbox.y2
                    h_overlap = max(0.0, min(label_line.bbox.x2, candidate.bbox.x2) - max(label_line.bbox.x1, candidate.bbox.x1))

                    if is_below and v_dist <= settings.KV_MAX_VERTICAL_DISTANCE and h_overlap > 10.0:
                        if v_dist < min_v_dist:
                            min_v_dist = v_dist
                            best_candidate = candidate
                            relation = "vertical_down"

            if best_candidate:
                associations.append(KeyValueAssociation(
                    label_text=label_line.text.strip(),
                    value_text=best_candidate.text.strip(),
                    label_bbox=label_line.bbox,
                    value_bbox=best_candidate.bbox,
                    page=label_line.page,
                    confidence=min(label_line.confidence, best_candidate.confidence),
                    geometric_relation=relation
                ))

        return associations

    @classmethod
    def validate_gstin_checksum(cls, gstin: str) -> Tuple[bool, Optional[str]]:
        """
        Validates 15-character Indian GSTIN via ISO 7064 Mod 11,10 algorithm.
        Format: 2 state digits + 10-char PAN + 1 entity num + 'Z' + 1 checksum char.
        """
        gstin = gstin.upper().strip()
        if len(gstin) != 15:
            return False, f"Invalid length {len(gstin)} (must be 15)"

        chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        char_map = {c: i for i, c in enumerate(chars)}

        factor = 1
        total = 0
        for i in range(14):
            code_point = char_map.get(gstin[i])
            if code_point is None:
                return False, f"Invalid character '{gstin[i]}' in GSTIN"
            digit = factor * code_point
            factor = 1 if factor == 2 else 2
            digit = (digit // 36) + (digit % 36)
            total += digit

        remainder = total % 36
        check_code = (36 - remainder) % 36
        expected_char = chars[check_code]

        if gstin[14] != expected_char:
            return False, f"Checksum mismatch: expected '{expected_char}', found '{gstin[14]}'"

        return True, None

    def _normalize_date(self, raw_date: str) -> str:
        cleaned = re.sub(r"[\s\.\-]", "/", raw_date.strip())
        return cleaned

