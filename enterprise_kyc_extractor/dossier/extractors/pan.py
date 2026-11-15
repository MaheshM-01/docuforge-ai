"""
DocuForge Enterprise Telecom KYC - Income Tax Department PAN Card Extractor
Autonomous extraction of 10-character PAN identifier, name, father's name, and DOB.
Notice: PAN card is non-address bearing (POI only).
"""

import re
from typing import Optional
import numpy as np
import pytesseract

from enterprise_kyc_extractor.dossier.extractors.base import IIDProofExtractor
from enterprise_kyc_extractor.models.schemas import ExtractedIDProof, IDProofType


class PANExtractor(IIDProofExtractor):
    """Extracts identity entities from Income Tax Permanent Account Number (PAN) cards."""

    PAN_REGEX = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
    DOB_REGEX = re.compile(r"\b(\d{2}[/\-\.]\d{2}[/\-\.]\d{4})\b")

    def extract(self, image: np.ndarray, page_number: int, raw_ocr: str = "") -> ExtractedIDProof:
        if not raw_ocr:
            raw_ocr = pytesseract.image_to_string(image)

        lines = [line.strip() for line in raw_ocr.split("\n") if line.strip()]

        pan_number = self._extract_pan_number(raw_ocr)
        holder_name, father_name = self._extract_names(lines)
        dob = self._extract_dob(raw_ocr)

        score = 0.50
        if pan_number != "UNKNOWN":
            score += 0.25
        if holder_name != "UNKNOWN":
            score += 0.15
        if father_name:
            score += 0.10

        return ExtractedIDProof(
            page_number=page_number,
            doc_type=IDProofType.PAN,
            doc_number_masked=pan_number,
            holder_name=holder_name,
            father_or_husband_name=father_name,
            dob_or_year=dob,
            gender=None,
            address=None,  # PAN cards do not contain address
            confidence=round(min(1.0, score), 4),
            is_address_bearing=False,
            raw_ocr_excerpt_sanitized=raw_ocr[:500]
        )

    def _extract_pan_number(self, text: str) -> str:
        matches = self.PAN_REGEX.findall(text)
        if matches:
            return matches[0]
        return "UNKNOWN"

    def _extract_names(self, lines: list) -> tuple[str, Optional[str]]:
        holder = "UNKNOWN"
        father = None
        for i, line in enumerate(lines):
            if any(k in line.lower() for k in ["income tax department", "govt of india"]):
                candidates = []
                for j in range(i + 1, min(i + 6, len(lines))):
                    cand = re.sub(r"[^A-Za-z\s]", "", lines[j]).strip()
                    if len(cand) >= 4 and not any(k in cand.lower() for k in ["permanent", "account", "card", "india"]):
                        candidates.append(cand)
                if len(candidates) >= 1:
                    holder = candidates[0]
                if len(candidates) >= 2:
                    father = candidates[1]
                break
        return holder, father

    def _extract_dob(self, text: str) -> Optional[str]:
        m = self.DOB_REGEX.search(text)
        return m.group(1) if m else None
