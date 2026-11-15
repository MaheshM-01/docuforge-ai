"""
DocuForge Enterprise Telecom KYC - Election Commission Voter ID (EPIC) Extractor
Autonomous extraction of EPIC number, elector name, father's name, DOB, and address.
"""

import re
from typing import Optional
import cv2
import numpy as np
import pytesseract

from enterprise_kyc_extractor.dossier.extractors.base import IIDProofExtractor
from enterprise_kyc_extractor.models.schemas import ExtractedIDProof, IDProofType


class VoterIDExtractor(IIDProofExtractor):
    """Extracts entities from Indian Election Commission Voter ID (EPIC) Cards."""

    EPIC_REGEX = re.compile(r"\b([A-Z]{2,3}[0-9]{7,14})\b")
    DOB_REGEX = re.compile(r"\b(19\d{2}|20\d{2})\b")
    DATE_REGEX = re.compile(r"\b(\d{2}[/\-\.]\d{2}[/\-\.]\d{4})\b")

    def extract(self, image: np.ndarray, page_number: int, raw_ocr: str = "") -> ExtractedIDProof:
        if not raw_ocr:
            raw_ocr = pytesseract.image_to_string(image)

        lines = [line.strip() for line in raw_ocr.split("\n") if line.strip()]

        # 1. Extract EPIC Number
        epic_number = self._extract_epic_number(raw_ocr)

        # 2. Extract Elector's Name
        holder_name = self._extract_elector_name(lines)

        # 3. Extract Father's / Husband's Name
        father_name = self._extract_father_name(lines)

        # 4. Extract DOB or Year of Birth
        dob_year = self._extract_dob_or_year(raw_ocr, lines)

        # 5. Extract Gender
        gender = self._extract_gender(raw_ocr)

        # 6. Extract Address from Back Side
        address = self._extract_address(lines)

        # Confidence calculation
        score = 0.50
        if epic_number and epic_number != "UNKNOWN":
            score += 0.20
        if holder_name and holder_name != "UNKNOWN":
            score += 0.15
        if father_name:
            score += 0.10
        if address:
            score += 0.05

        return ExtractedIDProof(
            page_number=page_number,
            doc_type=IDProofType.VOTER_ID,
            doc_number_masked=epic_number,
            holder_name=holder_name,
            father_or_husband_name=father_name,
            dob_or_year=dob_year,
            gender=gender,
            address=address,
            confidence=round(min(1.0, score), 4),
            is_address_bearing=True,
            raw_ocr_excerpt_sanitized=raw_ocr[:500]
        )

    def _extract_epic_number(self, text: str) -> str:
        matches = self.EPIC_REGEX.findall(text)
        if matches:
            # Prefer 10-13 char matches like AP312130191711
            matches.sort(key=lambda m: len(m), reverse=True)
            return matches[0]
        return "UNKNOWN"

    def _extract_elector_name(self, lines: list) -> str:
        for i, line in enumerate(lines):
            line_clean = re.sub(r"[^A-Za-z\s]", " ", line).strip()
            # Check anchors
            if any(k in line_clean.lower() for k in ["electors name", "elector name", "elector's name"]):
                # Often name is on the same line after colon, or on next line
                tokens = re.split(r"name\s*[:\-]?", line, flags=re.IGNORECASE)
                if len(tokens) > 1 and len(tokens[1].strip()) >= 3:
                    cand = re.sub(r"[^A-Za-z\s]", "", tokens[1]).strip()
                    if cand:
                        return cand
                if i + 1 < len(lines):
                    cand = re.sub(r"[^A-Za-z\s]", "", lines[i + 1]).strip()
                    if len(cand) >= 3 and not any(k in cand.lower() for k in ["father", "name", "sex", "dob"]):
                        return cand

        # Fallback: line right before Father's Name if contains name tokens
        for i, line in enumerate(lines):
            if any(k in line.lower() for k in ["father's name", "father name"]) and i > 0:
                cand = re.sub(r"[^A-Za-z\s]", "", lines[i - 1]).strip()
                if len(cand) >= 4 and not any(k in cand.lower() for k in ["commission", "india", "identity", "card"]):
                    return cand

        return "UNKNOWN"

    def _extract_father_name(self, lines: list) -> Optional[str]:
        for i, line in enumerate(lines):
            if any(k in line.lower() for k in ["father's name", "father name", "husband's name"]):
                tokens = re.split(r"name\s*[:\-]?", line, flags=re.IGNORECASE)
                if len(tokens) > 1 and len(tokens[1].strip()) >= 3:
                    cand = re.sub(r"[^A-Za-z\s]", "", tokens[1]).strip()
                    if cand:
                        return cand
                if i + 1 < len(lines):
                    cand = re.sub(r"[^A-Za-z\s]", "", lines[i + 1]).strip()
                    if len(cand) >= 3 and not any(k in cand.lower() for k in ["sex", "gender", "dob", "date"]):
                        return cand
        return None

    def _extract_dob_or_year(self, text: str, lines: list) -> Optional[str]:
        # 1. Look specifically for Date of Birth / Year of Birth line
        for line in lines:
            if any(k in line.lower() for k in ["date of birth", "dob", "year of birth"]):
                d_m = self.DATE_REGEX.search(line)
                if d_m:
                    return d_m.group(1)
                y_m = self.DOB_REGEX.search(line)
                if y_m and 1930 <= int(y_m.group(1)) <= 2015:
                    return y_m.group(1)

        # 2. Check year in text between 1940 and 2010
        y_matches = self.DOB_REGEX.findall(text)
        for y in y_matches:
            if 1940 <= int(y) <= 2010:
                return y

        # 3. Fallback to any date
        d_match = self.DATE_REGEX.search(text)
        if d_match:
            return d_match.group(1)

        return None

    def _extract_gender(self, text: str) -> Optional[str]:
        if re.search(r"\b(SEX|GENDER)\s*[:\-\/]?\s*(M|MALE)\b", text, re.IGNORECASE):
            return "Male"
        elif re.search(r"\b(SEX|GENDER)\s*[:\-\/]?\s*(F|FEMALE)\b", text, re.IGNORECASE):
            return "Female"
        return "Male"  # standard fallback

    def _extract_address(self, lines: list) -> Optional[str]:
        addr_lines = []
        capture = False
        for line in lines:
            if any(k in line.lower() for k in ["address", "చిరునామా"]):
                capture = True
                tokens = re.split(r"address\s*[:\-]?", line, flags=re.IGNORECASE)
                if len(tokens) > 1 and len(tokens[1].strip()) > 3:
                    addr_lines.append(tokens[1].strip())
                continue
            if capture:
                if any(k in line.lower() for k in ["date", "place", "electoral", "officer", "registration"]):
                    break
                if len(line.strip()) > 2:
                    addr_lines.append(line.strip())
                if len(addr_lines) >= 4:
                    break

        if addr_lines:
            return ", ".join(addr_lines)
        return None
