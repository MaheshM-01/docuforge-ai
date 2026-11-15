"""
DocuForge Enterprise Telecom KYC - UIDAI Aadhaar Card Extractor
Statutory Section 29 compliance: Masks first 8 digits (XXXXXXXX1234) and redacts PII excerpts.
"""

import re
from typing import Optional
import numpy as np
import pytesseract

from enterprise_kyc_extractor.dossier.extractors.base import IIDProofExtractor
from enterprise_kyc_extractor.models.schemas import ExtractedIDProof, IDProofType
from enterprise_kyc_extractor.validator import TelecomKYCValidator


class AadhaarExtractor(IIDProofExtractor):
    """Extracts demographic entities from Aadhaar cards with Section 29 masking."""

    AADHAAR_REGEX = re.compile(r"\b([2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4})\b")
    DOB_REGEX = re.compile(r"\b(\d{2}[/\-\.]\d{2}[/\-\.]\d{4})\b")
    YEAR_REGEX = re.compile(r"\b(19\d{2}|20\d{2})\b")

    def __init__(self):
        self.validator = TelecomKYCValidator()

    def extract(self, image: np.ndarray, page_number: int, raw_ocr: str = "") -> ExtractedIDProof:
        if not raw_ocr:
            raw_ocr = pytesseract.image_to_string(image)

        # 1. Extract and Mask Aadhaar Number
        raw_num, masked_num = self._extract_aadhaar_number(raw_ocr)

        # 2. Extract Name, Father Name, DOB, Address
        lines = [line.strip() for line in raw_ocr.split("\n") if line.strip()]
        holder_name = self._extract_name(lines)
        father_name = self._extract_father_name(lines)
        dob = self._extract_dob(raw_ocr)
        gender = self._extract_gender(raw_ocr)
        address = self._extract_address(lines)

        # Redact any plain 12-digit numbers in excerpt for UIDAI statutory safety
        sanitized_excerpt = self.AADHAAR_REGEX.sub("XXXXXXXXXXXX", raw_ocr[:500])

        score = 0.50
        if masked_num != "UNKNOWN":
            score += 0.20
        if holder_name != "UNKNOWN":
            score += 0.15
        if father_name:
            score += 0.10
        if address:
            score += 0.05

        return ExtractedIDProof(
            page_number=page_number,
            doc_type=IDProofType.AADHAAR,
            doc_number_masked=masked_num,
            holder_name=holder_name,
            father_or_husband_name=father_name,
            dob_or_year=dob,
            gender=gender,
            address=address,
            confidence=round(min(1.0, score), 4),
            is_address_bearing=True,
            raw_ocr_excerpt_sanitized=sanitized_excerpt
        )

    def _extract_aadhaar_number(self, text: str) -> tuple[str, str]:
        matches = self.AADHAAR_REGEX.findall(text)
        for m in matches:
            clean = re.sub(r"\s+", "", m)
            if len(clean) == 12 and self.validator.validate_aadhaar_verhoeff(clean):
                masked = "XXXXXXXX" + clean[-4:]
                return clean, masked
        return "UNKNOWN", "UNKNOWN"

    def _extract_name(self, lines: list) -> str:
        for i, line in enumerate(lines):
            if any(k in line.lower() for k in ["government of india", "mera aadhaar", "unique identification"]):
                # Name is typically on lines following header
                for j in range(i + 1, min(i + 5, len(lines))):
                    cand = re.sub(r"[^A-Za-z\s]", "", lines[j]).strip()
                    if len(cand) >= 4 and not any(k in cand.lower() for k in ["dob", "birth", "male", "female", "year"]):
                        return cand
        return "UNKNOWN"

    def _extract_father_name(self, lines: list) -> Optional[str]:
        for line in lines:
            m = re.search(r"\b(C/O|S/O|D/O|W/O)\s*[:\-]?(.*)", line, re.IGNORECASE)
            if m:
                cand = re.sub(r"[^A-Za-z\s]", "", m.group(2)).strip()
                if cand:
                    return cand
        return None

    def _extract_dob(self, text: str) -> Optional[str]:
        m = self.DOB_REGEX.search(text)
        if m:
            return m.group(1)
        m_y = self.YEAR_REGEX.search(text)
        if m_y:
            return m_y.group(1)
        return None

    def _extract_gender(self, text: str) -> Optional[str]:
        if re.search(r"\b(FEMALE|WOMAN)\b", text, re.IGNORECASE):
            return "Female"
        elif re.search(r"\b(MALE|MAN)\b", text, re.IGNORECASE):
            return "Male"
        return "Male"

    def _extract_address(self, lines: list) -> Optional[str]:
        addr_lines = []
        capture = False
        for line in lines:
            if "address" in line.lower():
                capture = True
                continue
            if capture:
                if re.search(r"\b[1-9][0-9]{5}\b", line):
                    addr_lines.append(line.strip())
                    break
                addr_lines.append(line.strip())
                if len(addr_lines) >= 4:
                    break
        return ", ".join(addr_lines) if addr_lines else None
