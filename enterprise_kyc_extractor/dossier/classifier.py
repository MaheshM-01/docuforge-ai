"""
DocuForge Enterprise Telecom KYC - Autonomous ID Proof Classifier
Classifies attached scan pages into Voter ID, Aadhaar, PAN, Driving License, Passport, or CAF.
"""

import re
from typing import Tuple
import numpy as np
import pytesseract

from enterprise_kyc_extractor.models.schemas import IDProofType


class IDProofClassifier:
    """Classifies attached government identity documents using fast layout and textual anchors."""

    # Document type signatures
    VOTER_KEYWORDS = ["election commission of india", "elector", "epic", "identity card", "భారత ఎన్నికల సంఘం", "ఓటరు"]
    AADHAAR_KEYWORDS = ["unique identification authority", "government of india", "uidai", "aadhaar", "mera aadhaar", "భారత విశిష్ట గుర్తింపు"]
    PAN_KEYWORDS = ["income tax department", "permanent account number", "govt. of india", "आयकर विभाग"]
    DL_KEYWORDS = ["driving licence", "driving license", "transport department", "union of india"]
    PASSPORT_KEYWORDS = ["passport", "republic of india", "ministry of external affairs"]
    CAF_KEYWORDS = ["customer acquisition form", "prepaid enrolment", "bharti airtel", "vodafone", "reliance jio", "status of subscriber"]

    @classmethod
    def classify_page(cls, image: np.ndarray, page_num: int) -> Tuple[IDProofType, float, str]:
        """
        Classifies an input page image into an IDProofType.
        
        Returns:
            Tuple of (IDProofType, confidence_score, raw_ocr_text)
        """
        if image is None or image.size == 0:
            return IDProofType.UNKNOWN, 0.0, ""

        # Check blurriness / blank page (Laplacian variance)
        gray = image if len(image.shape) == 2 else cv2_gray(image)
        variance = float(gray.var())
        if variance < 30.0:
            return IDProofType.UNKNOWN, 0.20, ""

        # Perform fast single-pass OCR
        try:
            raw_ocr = pytesseract.image_to_string(image)
        except Exception:
            return IDProofType.UNKNOWN, 0.10, ""

        text_lower = raw_ocr.lower()

        # 1. Check if CAF Page
        if any(k in text_lower for k in cls.CAF_KEYWORDS) or page_num == 1:
            # If it's page 1 and contains telecom form terms, note as CAF
            if any(k in text_lower for k in ["airtel", "prepaid", "enrolment", "subscriber", "mobile no"]):
                return IDProofType.UNKNOWN, 0.95, raw_ocr

        # 2. Check Voter ID (EPIC)
        voter_score = sum(1 for k in cls.VOTER_KEYWORDS if k in text_lower)
        has_epic_pattern = bool(re.search(r"\b[A-Z]{2,3}[0-9]{7,10}\b", raw_ocr))
        if voter_score >= 1 or has_epic_pattern:
            conf = min(1.0, 0.60 + (voter_score * 0.15) + (0.20 if has_epic_pattern else 0.0))
            return IDProofType.VOTER_ID, round(conf, 4), raw_ocr

        # 3. Check Aadhaar Card
        aadhaar_score = sum(1 for k in cls.AADHAAR_KEYWORDS if k in text_lower)
        has_aadhaar_pattern = bool(re.search(r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b", raw_ocr))
        if aadhaar_score >= 1 or has_aadhaar_pattern:
            conf = min(1.0, 0.60 + (aadhaar_score * 0.15) + (0.20 if has_aadhaar_pattern else 0.0))
            return IDProofType.AADHAAR, round(conf, 4), raw_ocr

        # 4. Check PAN Card
        pan_score = sum(1 for k in cls.PAN_KEYWORDS if k in text_lower)
        has_pan_pattern = bool(re.search(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", raw_ocr))
        if pan_score >= 1 or has_pan_pattern:
            conf = min(1.0, 0.60 + (pan_score * 0.15) + (0.20 if has_pan_pattern else 0.0))
            return IDProofType.PAN, round(conf, 4), raw_ocr

        # 5. Check Driving License
        dl_score = sum(1 for k in cls.DL_KEYWORDS if k in text_lower)
        if dl_score >= 1:
            return IDProofType.DRIVING_LICENSE, 0.85, raw_ocr

        # 6. Check Passport
        passport_score = sum(1 for k in cls.PASSPORT_KEYWORDS if k in text_lower)
        if passport_score >= 1:
            return IDProofType.PASSPORT, 0.85, raw_ocr

        return IDProofType.UNKNOWN, 0.40, raw_ocr


def cv2_gray(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
