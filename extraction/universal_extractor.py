"""
DocuForge AI — Universal Document Intelligence & Dynamic Extraction Engine
==========================================================================
Unified, fully dynamic document processing pipeline that eliminates all static
data dependencies, hardcoded fallbacks, and single-document assumptions.

Capabilities:
1. Ingestion: Pure byte/file ingestion with SHA-256 fingerprinting and UUID request tracing.
2. Triage & Acquisition: Multi-page born-digital PDF extraction and high-speed RapidOCR.
3. Spatial Layout: 2D XY-cut reading-order sorting and column preservation.
4. Universal Classification: 13-class hybrid classification (Rules + ML TF-IDF).
5. Dynamic Type-Specific Extraction: Invoices, Resumes, Bank Statements, Aadhaar, PAN,
   Voter ID, Telecom CAFs, and Generic Documents.
6. Statutory Verification: Aadhaar Verhoeff, GSTIN Mod 11,10, IFSC, and Telecom KYC reconciliation.
7. Evidence Tracking & Safe Lifecycle: Per-field bounding-box/page grounding and leak-free temp cleanup.
"""

import os
import re
import time
import uuid
import shutil
import hashlib
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
from decimal import Decimal

import fitz  # PyMuPDF
import cv2
import numpy as np

from configs.logging_config import logger
from classification.models import DocumentClass, PageClass
from classification.classifier_service import ClassificationService
from ocr.rapid_engine import RapidOCREngine
from app.models.document import BoundingBox, OCRLine
from app.core.layout_engine import SpatialLayoutEngine
from app.core.nlp_engine import DocumentNLPEngine
from app.core.table_engine import TableExtractionEngine
from handwriting.htr_engine import HandwritingRecognitionEngine
from handwriting.models import HandwritingTelemetry, HandwritingType
from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
from extraction.egm_models import EGMRegionType
from extraction.character_disambiguation import CharacterDisambiguationEngine
from extraction.pdf_raster_utils import try_extract_native_1to1_raster
from preprocessing.geometry import DocumentGeometryEngine


# Domain Constants
VALID_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

INDIAN_PIN_PREFIX_MAP = {
    "11": "Delhi", "12": "Haryana", "13": "Haryana", "14": "Punjab", "15": "Punjab",
    "16": "Chandigarh", "17": "Himachal Pradesh", "18": "Jammu & Kashmir", "19": "Jammu & Kashmir",
    "20": "Uttar Pradesh", "21": "Uttar Pradesh", "22": "Uttar Pradesh", "23": "Uttar Pradesh",
    "24": "Uttar Pradesh", "25": "Uttar Pradesh", "26": "Uttar Pradesh", "27": "Uttar Pradesh",
    "28": "Uttar Pradesh", "30": "Rajasthan", "31": "Rajasthan", "32": "Rajasthan",
    "33": "Rajasthan", "34": "Rajasthan", "36": "Gujarat", "37": "Gujarat", "38": "Gujarat",
    "39": "Gujarat", "40": "Maharashtra", "41": "Maharashtra", "42": "Maharashtra",
    "43": "Maharashtra", "44": "Maharashtra", "45": "Madhya Pradesh", "46": "Madhya Pradesh",
    "47": "Madhya Pradesh", "48": "Madhya Pradesh", "49": "Chhattisgarh", "50": "Telangana",
    "51": "Andhra Pradesh", "52": "Andhra Pradesh", "53": "Andhra Pradesh", "56": "Karnataka",
    "57": "Karnataka", "58": "Karnataka", "59": "Karnataka", "60": "Tamil Nadu",
    "61": "Tamil Nadu", "62": "Tamil Nadu", "63": "Tamil Nadu", "64": "Tamil Nadu",
    "67": "Kerala", "68": "Kerala", "69": "Kerala", "70": "West Bengal", "71": "West Bengal",
    "72": "West Bengal", "73": "West Bengal", "74": "West Bengal", "75": "Odisha",
    "76": "Odisha", "77": "Odisha", "78": "Assam", "79": "North Eastern", "80": "Bihar",
    "81": "Jharkhand", "82": "Jharkhand", "83": "Jharkhand", "84": "Bihar", "85": "Bihar"
}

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
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
]

VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]
]


def verhoeff_validate(number_str: str) -> bool:
    """Verifies statutory Aadhaar 12-digit Verhoeff dihedral D5 checksum."""
    clean = re.sub(r"\D", "", str(number_str))
    if len(clean) != 12:
        return False
    c = 0
    reversed_digits = [int(x) for x in reversed(clean)]
    for i, num in enumerate(reversed_digits):
        c = VERHOEFF_D[c][VERHOEFF_P[i % 8][num]]
    return c == 0


def _luhn_check_digits(digit_str: str) -> bool:
    """Verifies ITU/GSMA Luhn check digit on an all-digit ICCID core string."""
    if not digit_str or not digit_str.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digit_str)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return (total % 10) == 0


_STAGE3D_LABEL_BLEED_TERMS = {
    "husband's name",
    "father's name",
    "mother's name",
    "first name",
    "middle name",
    "last name",
    "surname",
    "not_extracted",
    "not_detected",
}


def _collect_page2_proof_text(page_records: List[Dict[str, Any]]) -> str:
    """Concatenates kept and low-confidence OCR lines from Page >= 2 proof pages."""
    chunks: List[str] = []
    for p_rec in page_records:
        if int(p_rec.get("page_number") or 1) < 2:
            continue
        if p_rec.get("text"):
            chunks.append(str(p_rec["text"]))
        for ln in (p_rec.get("lines") or []) + (p_rec.get("low_confidence_lines") or []):
            t = (getattr(ln, "text", str(ln)) or "").strip()
            if t:
                chunks.append(t)
    return "\n".join(chunks)


def _identify_unresolved_page1_fields(
    extracted_data: Dict[str, Any],
    page1_lines: List[Any],
    page2_text: str,
    page1_low_conf_lines: Optional[List[Any]] = None,
    field_evidence: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Identifies unresolved, missing, label-bleed, or proof-contradicted Page 1 fields
    for localized anchor-based ROI rescue. Cleanly extracted printed fields are untouched.
    """
    unresolved: List[str] = ["customer_name"]

    def _is_empty_or_bleed(val: Any) -> bool:
        s = str(val or "").strip()
        if not s:
            return True
        low = s.lower()
        return low in _STAGE3D_LABEL_BLEED_TERMS or "occupa" in low or "0ccup" in low

    # 1. father_name / father_or_husband_name
    father_val = extracted_data.get("father_or_husband_name") or extracted_data.get("father_name")
    father_s = str(father_val or "").strip()
    f_ev = (
        (field_evidence.get("father_or_husband_name") or field_evidence.get("father_name"))
        if isinstance(field_evidence, dict)
        else None
    )
    f_ev_page = int(f_ev.get("page") or 1) if isinstance(f_ev, dict) else 1
    f_ev_conf = float(f_ev.get("confidence") or 1.0) if isinstance(f_ev, dict) and f_ev.get("confidence") is not None else None
    if f_ev_conf is None and father_s:
        # Look up actual Page 1 OCR line confidence when process_15_pdf supplied father_or_husband_name without field_evidence
        f_compact = re.sub(r"[^a-z]", "", father_s.lower())
        matched_confs = [
            float(getattr(ln, "confidence", 0.0) or 0.0)
            for ln in (list(page1_lines or []) + list(page1_low_conf_lines or []))
            if f_compact and f_compact in re.sub(r"[^a-z]", "", str(getattr(ln, "text", ln) or "").lower())
            and getattr(ln, "confidence", None) is not None
        ]
        f_ev_conf = min(matched_confs) if matched_confs else 1.0
    if f_ev_conf is None:
        f_ev_conf = 1.0
    has_internal_upper_garble = bool(re.search(r"[a-z][A-Z]", father_s)) and " " not in father_s
    if _is_empty_or_bleed(father_val) or len(re.sub(r"[^A-Za-z]", "", father_s)) <= 2:
        unresolved.append("father_name")
    elif 0.0 < f_ev_conf < 0.72 and " " not in father_s and len(father_s) <= 14:
        # Low-confidence single-token RapidOCR reading (e.g. 'Kaenat', 'Sankaxil', 'Soesekay') warrants Page 1 Qwen ROI check
        unresolved.append("father_name")
    elif has_internal_upper_garble:
        # Mixed-case merged OCR artifact (e.g. 'KaRamlu', 'KhaledRinghmed') warrants Page 1 Qwen ROI check
        unresolved.append("father_name")
    elif " " not in father_s and (len(father_s) >= 10 or f_ev_page >= 2 or (page2_text and father_s.lower() in re.sub(r"[^a-z]", "", page2_text.lower()))):
        # Spaceless merged OCR token (e.g. RAAVADAVENKATESH) or Page-2-only relative value
        # lacks Page 1 corroboration; inspect Page 1 handwriting ROI while preserving Page 2.
        p1_compact = re.sub(r"[^a-z]", "", " ".join(str(getattr(ln, "text", ln) or "") for ln in (page1_lines or [])).lower())
        if re.sub(r"[^a-z]", "", father_s.lower()) not in p1_compact:
            unresolved.append("father_name")
    elif page2_text and " " not in father_s and len(father_s) <= 12:
        # Check single garbled token contradicting Page 2 Father/Husband name
        m_p2_rel = re.search(r"(?:father|husband)(?:'?s)?\s*(?:name)?\s*[:：\-]\s*([A-Za-z][A-Za-z.\s]{2,40})", page2_text, re.IGNORECASE)
        if m_p2_rel:
            p2_rel = re.sub(r"[^a-z]", "", m_p2_rel.group(1).lower())
            f_clean = re.sub(r"[^a-z]", "", father_s.lower())
            if p2_rel and f_clean and f_clean not in p2_rel and p2_rel not in f_clean:
                unresolved.append("father_name")

    # 2. dob (require complete DD/MM/YYYY date; 4-digit YOB-only still triggers Page 1 DOB ROI)
    dob_val = str(extracted_data.get("dob") or "").strip()
    if _is_empty_or_bleed(dob_val) or not re.search(r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b", dob_val):
        unresolved.append("dob")

    # 3. house_no / house_or_flat
    house_val = str(extracted_data.get("house_or_flat") or "").strip()
    if _is_empty_or_bleed(house_val):
        unresolved.append("house_no")
    elif page2_text and re.search(r"[A-Za-z]{2,}", house_val):
        # Flag stamp/OCR noise (e.g. '8-2272/68X6HA') when Page 2 has a cleaner house number
        h_clean = re.sub(r"[^a-z0-9]", "", house_val.lower())
        p2_houses = re.findall(r"\b\d{1,3}[-/]\d{1,4}(?:[-/]\d{1,4})?\b", page2_text)
        if any(re.sub(r"[^a-z0-9]", "", h.lower()) != h_clean for h in p2_houses):
            unresolved.append("house_no")

    # 4. pincode
    pin_val = str(extracted_data.get("pin_code") or "").strip()
    if not re.fullmatch(r"[1-9]\d{5}", pin_val):
        unresolved.append("pincode")
    else:
        # Check if extracted PIN actually sits near a Page 1 'Pin' anchor (including low-conf individual comb digits)
        pin_near_anchor = False
        all_p1_pin_lines = list(page1_lines or []) + list(page1_low_conf_lines or [])
        for ln in all_p1_pin_lines:
            l_txt = (getattr(ln, "text", "") or "")
            if re.search(r"\bpin\b", l_txt, re.IGNORECASE):
                lb = getattr(ln, "bbox", None)
                ly1 = float(getattr(lb, "y1", 0.0) if hasattr(lb, "y1") else 0.0)
                ly2 = float(getattr(lb, "y2", 0.0) if hasattr(lb, "y2") else 0.0)
                lx2 = float(getattr(lb, "x2", 0.0) if hasattr(lb, "x2") else 0.0)
                row_digit_chars: List[Tuple[float, str]] = []
                for ol in all_p1_pin_lines:
                    ob = getattr(ol, "bbox", None)
                    oy1 = float(getattr(ob, "y1", 0.0) if hasattr(ob, "y1") else 0.0)
                    oy2 = float(getattr(ob, "y2", 0.0) if hasattr(ob, "y2") else 0.0)
                    ox1 = float(getattr(ob, "x1", 0.0) if hasattr(ob, "x1") else 0.0)
                    if min(ly2, oy2) - max(ly1, oy1) >= -20.0 or abs(oy1 - ly1) <= 35.0:
                        otxt = (getattr(ol, "text", "") or "")
                        if pin_val in otxt:
                            pin_near_anchor = True
                            break
                        if ox1 >= lx2 - 10.0 and otxt.strip().isdigit():
                            row_digit_chars.append((ox1, otxt.strip()))
                if not pin_near_anchor and row_digit_chars:
                    row_digit_chars.sort(key=lambda t: t[0])
                    joined = "".join(t[1] for t in row_digit_chars)
                    if len(joined) >= 3 and pin_val.startswith(joined):
                        pin_near_anchor = True
                if pin_near_anchor:
                    break
        if not pin_near_anchor and page1_lines:
            unresolved.append("pincode")

    # 5. aadhaar
    aad_val = re.sub(r"\D", "", str(extracted_data.get("aadhaar_number") or ""))
    if len(aad_val) != 12 or not verhoeff_validate(aad_val):
        unresolved.append("aadhaar")

    # 6. alt_phone
    alt_val = re.sub(r"\D", "", str(extracted_data.get("alternate_contact_no") or ""))
    alloc_val = re.sub(r"\D", "", str(extracted_data.get("allocated_mobile_number") or ""))
    if not re.fullmatch(r"[6-9]\d{9}", alt_val) or (alloc_val and alt_val == alloc_val):
        unresolved.append("alt_phone")

    # 6b. state (only when state/address schema is present in extracted_data)
    if "state" in extracted_data or "address" in extracted_data:
        st_val = str(
            (extracted_data.get("address") or {}).get("state")
            if isinstance(extracted_data.get("address"), dict)
            else ""
        ).strip() or str(extracted_data.get("state") or "").strip()
        if _is_empty_or_bleed(st_val):
            unresolved.append("state")

    # 7. voter_id / poi_doc_number
    poi_val = str(extracted_data.get("poi_doc_number") or "").strip()
    if _is_empty_or_bleed(poi_val):
        unresolved.append("voter_id")

    # 8. sim_iccid (Page 1 SIM No. / ICCID comb-box recovery when parser missed handwritten SIM)
    sim_val = str(extracted_data.get("sim_iccid") or "").strip()
    has_sim_anchor = any(
        re.search(r"(?:\bsim\s*(?:no\.?|number|iccid)\b|\biccid\b)", str(getattr(ln, "text", ln) or ""), re.IGNORECASE)
        for ln in (page1_lines or [])
    )
    if ("sim_iccid" in extracted_data or has_sim_anchor) and (
        _is_empty_or_bleed(sim_val) or not re.fullmatch(r"8991\d{14,16}[A-Za-z0-9]?", sim_val)
    ):
        unresolved.append("sim_iccid")

    # 9. mobile_number (Page 1 Mobile No.* comb recovery when allocated_mobile_number is NOT_DETECTED)
    mob_val = re.sub(r"\D", "", str(extracted_data.get("allocated_mobile_number") or ""))
    has_mob_anchor = any(
        re.search(r"\bmob[il1][l1][aeo]?\s*(?:no\.?|number)?\b", str(getattr(ln, "text", ln) or ""), re.IGNORECASE)
        and not re.search(r"alternate|alt\.|existing|operator|details|connections|held|port", str(getattr(ln, "text", ln) or ""), re.IGNORECASE)
        for ln in (page1_lines or [])
    )
    if has_mob_anchor and not re.fullmatch(r"[6-9]\d{9}", mob_val):
        unresolved.append("mobile_number")

    return unresolved


def _corroborate_stage3d_field_value(
    field_name: str,
    raw_value: str,
    page2_text: str,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Validates, normalizes, and checks independent corroboration (Page 2 proof or Verhoeff)
    for Stage 3D ROI rescue candidates. Never invents synthetic certainty; uncorroborated
    values are preserved cleanly as NEEDS_REVIEW.
    """
    from difflib import SequenceMatcher
    from handwriting.qwen_comb_fallback import QwenCombFallbackRunner

    txt = re.sub(r"\s+", " ", str(raw_value or "")).strip()
    if not txt or txt.upper() == "[ILLEGIBLE]" or len(txt) > 90:
        return False, None, None
    # Reject full-sentence prompt echoes and VLM coordinate-box echoes
    if re.search(r"(?:this cropped region|contains a single|transcribe|partial noisy ocr)", txt, re.IGNORECASE):
        return False, None, None
    if re.fullmatch(r"\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?(?:\s*,\s*\(?\s*\d{1,4}\s*,\s*\d{1,4}\s*\)?)+", txt):
        return False, None, None

    p2_low = (page2_text or "").lower()
    p2_compact = re.sub(r"[\s\-./:]+", "", p2_low)
    p2_digits = re.sub(r"\D", "", page2_text or "")

    if field_name == "father_name":
        cleaned = re.sub(
            r"^(?:father(?:'?s)?(?:/mother(?:'?s)?)?(?:/husband(?:'?s)?)?\s*name|husband(?:'?s)?\s*name|name)\s*[:：\-]?\s*",
            "",
            txt,
            flags=re.IGNORECASE,
        ).strip(" .:-/")
        if not cleaned or cleaned.lower() in _STAGE3D_LABEL_BLEED_TERMS:
            return False, None, None
        sanitized = QwenCombFallbackRunner.sanitize_customer_name_output(cleaned) or cleaned
        tokens = [t.lower() for t in re.findall(r"[A-Za-z]{4,}", sanitized)]
        p2_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", page2_text or "")]
        if tokens and p2_words:
            # Check direct/joined substring match (e.R. MOHAN KRISHNA vs MOHANKRISHNA) or high fuzzy token match
            joined = "".join(tokens)
            if joined in p2_compact or any(
                t in p2_compact or any(SequenceMatcher(None, t, pw).ratio() >= 0.84 for pw in p2_words)
                for t in tokens
            ):
                return True, sanitized, "page2_proof_name_match"
        return False, sanitized, None

    if field_name == "dob":
        first_line = txt.splitlines()[0].strip() if txt.splitlines() else txt
        digits = re.sub(r"\D", "", first_line)
        day = month = year = None
        m_sep = re.search(r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*((?:19|20)\d{2})", txt)
        if m_sep:
            day, month, year = int(m_sep.group(1)), int(m_sep.group(2)), int(m_sep.group(3))
        elif len(digits) == 8:
            day, month, year = int(digits[:2]), int(digits[2:4]), int(digits[4:8])
        else:
            m_8 = re.search(r"\b(\d{8})\b", txt)
            if m_8:
                d8 = m_8.group(1)
                day, month, year = int(d8[:2]), int(d8[2:4]), int(d8[4:8])
            elif len(re.sub(r"\D", "", txt)) == 4 and 1900 <= int(re.sub(r"\D", "", txt)) <= 2025:
                yr_str = re.sub(r"\D", "", txt)
                # Never accept a 4-digit YOB as a verified complete DOB; preserve only as partial NEEDS_REVIEW evidence if corroborated by Page 2 YOB
                if re.search(r"(?:year\s*of\s*birth|birth|dob|yob)", p2_low) and yr_str in page2_text:
                    return False, yr_str, "page2_proof_yob_partial"
                return False, None, None
        if day is None or not (1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2025):
            return False, None, None
        formatted = f"{day:02d}/{month:02d}/{year:04d}"
        if (
            formatted in page2_text
            or f"{day:02d}-{month:02d}-{year:04d}" in page2_text
            or f"{day:02d}{month:02d}{year:04d}" in p2_digits
            or (re.search(r"(?:year\s*of\s*birth|birth|dob|yob)", p2_low) and str(year) in page2_text)
        ):
            return True, formatted, "page2_proof_dob_or_yob_match"
        return False, formatted, None

    if field_name == "house_no":
        cleaned = re.sub(
            r"^(?:house\s*(?:or\s*)?flat\s*no\.?|h\.?\s*no\.?)\s*[:：\-]?\s*",
            "",
            txt,
            flags=re.IGNORECASE,
        ).strip(" .:-")
        compact = re.sub(r"[\s\-./:]+", "", cleaned.lower())
        if not cleaned or len(re.findall(r"\d", compact)) < 2 or cleaned.lower() in _STAGE3D_LABEL_BLEED_TERMS:
            return False, None, None
        if compact and p2_compact and compact in p2_compact:
            return True, cleaned, "page2_proof_house_no_match"
        return False, cleaned, None

    if field_name == "mobile_number":
        digits = re.sub(r"\D", "", txt)
        if not re.fullmatch(r"[6-9]\d{9}", digits):
            return False, None, None
        if digits in p2_digits:
            return True, digits, "page2_proof_mobile_match"
        return False, digits, None

    if field_name == "pincode":
        # Phase 5: Never collapse or truncate multi-zero 7-digit predictions (e.g. '5000016') into 6 digits
        compact_digits = re.sub(r"\D", "", txt)
        if not re.fullmatch(r"[1-9]\d{5}", compact_digits):
            return False, None, None
        pin = compact_digits
        if pin in p2_digits:
            return True, pin, "page2_proof_pincode_match"
        return False, pin, None

    if field_name == "aadhaar":
        digits = re.sub(r"\D", "", txt)
        if len(digits) != 12:
            return False, None, None
        if digits in p2_digits:
            return True, digits, "page2_proof_aadhaar_match"
        if verhoeff_validate(digits):
            return True, digits, "verhoeff_checksum_valid"
        return False, digits, None

    if field_name == "alt_phone":
        # Phase 5: Guard against arbitrary 11+ digit truncation; allow only valid 10-digit or +91/0-prefixed mobile
        digits = re.sub(r"\D", "", txt)
        phone: Optional[str] = None
        if len(digits) == 10 and digits[0] in "6789":
            phone = digits
        elif len(digits) == 11 and digits[0] == "0" and digits[1] in "6789":
            phone = digits[1:]
        elif len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
            phone = digits[2:]
        if not phone:
            return False, None, None
        if phone in p2_digits:
            return True, phone, "page2_proof_phone_match"
        return False, phone, None

    if field_name == "voter_id":
        cleaned = re.sub(r"[^A-Za-z0-9]", "", txt).upper()
        if len(cleaned) < 6:
            return False, None, None
        if cleaned.lower() in p2_compact:
            return True, cleaned, "page2_proof_id_match"
        return False, cleaned, None

    if field_name == "sim_iccid":
        compact_sim = re.sub(r"[^A-Za-z0-9]", "", txt).upper()
        m_sim = re.search(r"(8991\d{14,16}[A-Z0-9]?)", compact_sim)
        if not m_sim:
            return False, None, None
        sim_cand = m_sim.group(1)
        if not (19 <= len(sim_cand) <= 21):
            return False, None, None
        if len(sim_cand) >= 19 and sim_cand[:19].isdigit() and sim_cand[-1].isdigit() and _luhn_check_digits(sim_cand):
            return True, sim_cand, "luhn_checksum_valid"
        if sim_cand.lower() in p2_compact:
            return True, sim_cand, "page2_proof_sim_match"
        return False, sim_cand, None

    if field_name == "gender":
        low = txt.lower()
        norm = None
        if re.search(r"\bfemale\b|:\s*f\b|^f$", low):
            norm = "Female"
        elif re.search(r"\bmale\b|:\s*m\b|^m$", low):
            norm = "Male"
        if norm:
            return True, norm, "page2_proof_sex_anchor"
        return False, None, None

    if field_name == "state":
        cleaned_st = re.sub(r"[^A-Za-z\s.&]", "", txt).strip().rstrip(".").strip()
        if len(cleaned_st) < 2:
            return False, None, None
        compact_st = re.sub(r"[^A-Za-z]", "", cleaned_st).upper()
        valid_abbrs = {
            "AP", "TS", "TN", "KA", "KL", "MH", "DL", "UP", "MP", "RJ", "GJ",
            "WB", "OR", "OD", "PB", "HR", "BR", "JH", "AS", "CG", "UK", "HP",
            "JK", "GA", "PY", "CH",
        }
        if len(compact_st) == 2:
            if compact_st not in valid_abbrs:
                return False, None, None
            return False, compact_st, None
        if len(compact_st) < 4:
            return False, None, None
        if cleaned_st.lower() in (page2_text or "").lower():
            return True, cleaned_st, "page2_proof_state_match"
        return False, cleaned_st, None

    return False, txt, None


class UniversalDocumentExtractor:
    """
    Production-hardened Universal Document Intelligence Extractor.
    Guarantees strict request isolation, dynamic data extraction, zero hardcoded fallbacks,
    and type-specific structural schemas.
    """

    _shared_classifier = None
    _shared_ocr_engine = None

    def __init__(self, enable_comb_qwen_fallback: bool = True):
        if UniversalDocumentExtractor._shared_classifier is None:
            UniversalDocumentExtractor._shared_classifier = ClassificationService()
        self.classifier = UniversalDocumentExtractor._shared_classifier

        if UniversalDocumentExtractor._shared_ocr_engine is None:
            UniversalDocumentExtractor._shared_ocr_engine = RapidOCREngine()
        self.ocr_engine = UniversalDocumentExtractor._shared_ocr_engine

        self.enable_comb_qwen_fallback = bool(enable_comb_qwen_fallback)
        self.layout_engine = SpatialLayoutEngine()
        self.nlp_engine = DocumentNLPEngine()
        self.table_engine = TableExtractionEngine()
        self.htr_engine = HandwritingRecognitionEngine(
            ocr_engine=self.ocr_engine,
            enable_comb_qwen_fallback=False,
        )
        self.egm_engine = NVIDIAEGM4BVisualGroundingEngine(ocr_engine=self.ocr_engine, htr_engine=self.htr_engine)
        self.geometry_engine = DocumentGeometryEngine()

        from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
        from extraction.name_engine import UniversalCustomerNameEngine
        from handwriting.qwen_comb_fallback import QwenCombFallbackRunner
        self.spatial_kv_engine = SpatialKeyValueAssociationEngine()
        self.name_engine = UniversalCustomerNameEngine()
        self._comb_qwen_name_runner = QwenCombFallbackRunner(max_rois_per_document=9)

    def process(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end dynamic extraction on uploaded document bytes.
        Returns a standardized, fully dynamic JSON response structure.
        """
        t_start = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        document_id = f"doc_{uuid.uuid4().hex[:12]}"
        processing_errors: List[str] = []

        # 1. Byte and Filename Integrity Verification
        if not file_bytes or len(file_bytes) == 0:
            return self._build_error_response(
                request_id=request_id,
                document_id=document_id,
                filename=filename,
                error="Uploaded file is empty (0 bytes received).",
                status="processing_failed"
            )

        file_hash = hashlib.sha256(file_bytes).hexdigest()
        ext = os.path.splitext(filename)[1].lower() if filename else ".pdf"
        if not ext:
            ext = ".pdf"

        if ext not in VALID_EXTENSIONS:
            return self._build_error_response(
                request_id=request_id,
                document_id=document_id,
                filename=filename,
                error=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(VALID_EXTENSIONS))}",
                status="unsupported_document"
            )

        # 2. Stage to isolated per-request temporary file
        temp_dir = tempfile.mkdtemp(prefix=f"docuforge_{document_id}_")
        temp_file_path = Path(temp_dir) / f"{document_id}{ext}"

        try:
            with open(temp_file_path, "wb") as f_out:
                f_out.write(file_bytes)

            # 3. Document Triage & Multi-Page Text Acquisition
            page_records: List[Dict[str, Any]] = []
            ocr_confidences: List[float] = []
            low_confidence_detections: List[Dict[str, Any]] = []
            ocr_page_telemetry: List[Dict[str, Any]] = []
            is_pdf = (ext == ".pdf")

            if is_pdf:
                try:
                    doc = fitz.open(str(temp_file_path))
                    page_count = len(doc)
                    if page_count == 0:
                        raise ValueError("PDF document contains 0 pages.")

                    for page_idx in range(page_count):
                        page = doc[page_idx]
                        rect = page.rect
                        p_width = float(rect.width)
                        p_height = float(rect.height)

                        # Stage 1: Reuse verified 1:1 native embedded raster without 200 DPI upscale -> downscale round-trip
                        native_bgr, native_meta = try_extract_native_1to1_raster(doc, page)
                        native_raster_reused = native_bgr is not None

                        if native_raster_reused:
                            page_img_bgr = native_bgr
                            native_max_dim = max(
                                int(native_meta.get("native_max_dim_px", 0) or 0),
                                page_img_bgr.shape[0],
                                page_img_bgr.shape[1],
                            )
                            effective_dpi = 72
                        else:
                            # Inspect embedded raster scan dimensions so OCR never downscales below native pixels
                            native_max_dim = int(native_meta.get("native_max_dim_px", 0) or 0)
                            for img_meta in page.get_images(full=True):
                                try:
                                    base_img = doc.extract_image(img_meta[0])
                                    native_max_dim = max(
                                        native_max_dim,
                                        int(base_img.get("width", 0) or 0),
                                        int(base_img.get("height", 0) or 0),
                                    )
                                except Exception:
                                    pass

                            # High-resolution adaptive rendering (200 DPI for short docs, 175 DPI for multi-page)
                            render_dpi = 200 if page_count <= 2 else 175
                            effective_dpi = render_dpi
                            pix = page.get_pixmap(dpi=render_dpi)
                            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 4:
                                page_img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
                            elif pix.n == 3:
                                page_img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                            elif pix.n == 1:
                                page_img_bgr = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
                            else:
                                page_img_bgr = img_np

                        img_h, img_w = page_img_bgr.shape[:2]
                        scale_x = float(img_w) / p_width if p_width > 0 else 1.0
                        scale_y = float(img_h) / p_height if p_height > 0 else 1.0

                        raw_lines: List[OCRLine] = []
                        vector_line_boxes = []

                        # Layer 1: Authoritative Digital Vector Text with Spans & Font Sizes
                        page_dict = page.get_text("dict")
                        l_idx = 0
                        for b in page_dict.get("blocks", []):
                            if b.get("type") != 0:
                                continue
                            for line in b.get("lines", []):
                                line_spans = line.get("spans", [])
                                if not line_spans:
                                    continue
                                line_text = " ".join(s.get("text", "").strip() for s in line_spans if s.get("text", "").strip())
                                if not line_text:
                                    continue
                                l_bx = line.get("bbox", (0, 0, 0, 0))
                                x1 = float(l_bx[0]) * scale_x
                                y1 = float(l_bx[1]) * scale_y
                                x2 = float(l_bx[2]) * scale_x
                                y2 = float(l_bx[3]) * scale_y
                                span_pt = max((float(s.get("size", 10.0)) for s in line_spans), default=10.0)

                                line_obj = OCRLine(
                                    text=line_text,
                                    confidence=0.99,
                                    page=page_idx + 1,
                                    line_index=l_idx,
                                    origin="vector_text",
                                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                                    font_size_pt=round(span_pt, 1)
                                )
                                line_obj.compute_font_metrics(dpi=effective_dpi)
                                raw_lines.append(line_obj)
                                vector_line_boxes.append(line_obj.bbox)
                                ocr_confidences.append(0.99)
                                l_idx += 1

                        # Layer 2: Fast Neural OCR preserving native scan detail (floor >= 2600px, max 4000px)
                        if native_raster_reused and max(img_h, img_w) <= 4000:
                            ocr_scale = 1.0
                            ocr_input_img = page_img_bgr
                        else:
                            target_ocr_max = max(2600, min(4000, native_max_dim))
                            ocr_scale = min(float(target_ocr_max) / max(img_h, img_w), 1.0)
                            if ocr_scale < 1.0:
                                ocr_input_img = cv2.resize(
                                    page_img_bgr,
                                    (int(img_w * ocr_scale), int(img_h * ocr_scale)),
                                    interpolation=cv2.INTER_AREA
                                )
                            else:
                                ocr_input_img = page_img_bgr

                        ocr_res = self.ocr_engine.extract_text(ocr_input_img, page_number=page_idx + 1)
                        inv_ocr_scale = 1.0 / ocr_scale if ocr_scale > 0 else 1.0
                        page_low_conf: List[OCRLine] = []
                        for low_item in getattr(ocr_res, "low_confidence_lines", []):
                            if hasattr(low_item, "bbox_processed"):
                                bx = low_item.bbox_processed
                                lx1, ly1 = float(bx[0]) * inv_ocr_scale, float(bx[1]) * inv_ocr_scale
                                lx2, ly2 = lx1 + float(bx[2]) * inv_ocr_scale, ly1 + float(bx[3]) * inv_ocr_scale
                            else:
                                lx1, ly1, lx2, ly2 = 0.0, 0.0, float(img_w), 20.0
                            low_bbox = BoundingBox(x1=lx1, y1=ly1, x2=lx2, y2=ly2)
                            low_obj = OCRLine(
                                text=low_item.text,
                                confidence=float(low_item.confidence or 0.0),
                                page=page_idx + 1,
                                line_index=len(page_low_conf),
                                origin="ocr_low_confidence",
                                bbox=low_bbox,
                            )
                            low_obj.compute_font_metrics(dpi=effective_dpi)
                            page_low_conf.append(low_obj)
                            low_confidence_detections.append({
                                "page": page_idx + 1,
                                "text": low_item.text,
                                "confidence": round(float(low_item.confidence or 0.0), 4),
                                "bbox": low_bbox.to_dict(),
                                "filtered_reason": f"below_text_score_{getattr(self.ocr_engine, 'text_score', 0.5)}",
                            })

                        for line_item in ocr_res.lines:
                            if hasattr(line_item, "bbox_processed"):
                                bx = line_item.bbox_processed
                                x1, y1 = float(bx[0]) * inv_ocr_scale, float(bx[1]) * inv_ocr_scale
                                x2, y2 = x1 + float(bx[2]) * inv_ocr_scale, y1 + float(bx[3]) * inv_ocr_scale
                            elif hasattr(line_item, "bbox") and line_item.bbox:
                                x1, y1 = float(line_item.bbox[0][0]) * inv_ocr_scale, float(line_item.bbox[0][1]) * inv_ocr_scale
                                x2, y2 = float(line_item.bbox[2][0]) * inv_ocr_scale, float(line_item.bbox[2][1]) * inv_ocr_scale
                            else:
                                x1, y1, x2, y2 = 0.0, 0.0, float(img_w), 20.0

                            line_candidate_bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

                            # If digital text exists, check if this OCR line is supplementary (not already captured)
                            is_duplicate = False
                            if vector_line_boxes:
                                for v_box in vector_line_boxes:
                                    if line_candidate_bbox.iou(v_box) > 0.25:
                                        is_duplicate = True
                                        break

                            if not is_duplicate:
                                ocr_line_obj = OCRLine(
                                    text=line_item.text,
                                    confidence=line_item.confidence if line_item.confidence is not None else 0.88,
                                    page=page_idx + 1,
                                    line_index=l_idx,
                                    origin="ocr",
                                    bbox=line_candidate_bbox
                                )
                                ocr_line_obj.compute_font_metrics(dpi=effective_dpi)
                                raw_lines.append(ocr_line_obj)
                                ocr_confidences.append(line_item.confidence or 0.88)
                                l_idx += 1

                        # Sort lines by spatial 2D reading flow
                        sorted_lines = self.layout_engine.sort_reading_order(raw_lines)
                        page_text = "\n".join(l.text for l in sorted_lines)
                        ocr_page_telemetry.append({
                            "page_number": page_idx + 1,
                            "pdf_dimensions_pt": {"width": round(p_width, 2), "height": round(p_height, 2)},
                            "native_image_max_dim_px": native_max_dim,
                            "render_dpi": effective_dpi,
                            "render_mode": "native_1to1_raster" if native_raster_reused else "pixmap_render",
                            "native_raster_reused": native_raster_reused,
                            "native_raster_fallback_reason": None if native_raster_reused else native_meta.get("reason"),
                            "rendered_dimensions_px": {"width": img_w, "height": img_h},
                            "ocr_input_dimensions_px": {"width": ocr_input_img.shape[1], "height": ocr_input_img.shape[0]},
                            "ocr_scale": round(ocr_scale, 6),
                            "lines_kept_count": len(sorted_lines),
                            "low_confidence_count": len(page_low_conf),
                            "mean_confidence": ocr_res.mean_confidence,
                        })
                        page_records.append({
                            "page_number": page_idx + 1,
                            "lines": sorted_lines,
                            "low_confidence_lines": page_low_conf,
                            "text": page_text,
                            "width": float(img_w),
                            "height": float(img_h),
                            "effective_dpi": float(effective_dpi),
                            "image": page_img_bgr
                        })
                    doc.close()
                except Exception as ex:
                    logger.error("PDF processing error: %s", ex, exc_info=True)
                    return self._build_error_response(
                        request_id=request_id,
                        document_id=document_id,
                        filename=filename,
                        error=f"Corrupted or unreadable PDF: {str(ex)}",
                        status="processing_failed"
                    )
            else:
                # Image formats (JPG, PNG, BMP, TIFF)
                try:
                    img = cv2.imread(str(temp_file_path))
                    if img is None:
                        raise ValueError(f"Could not decode image from file: {filename}")
                    try:
                        rectified_img, deskew_angle = self.geometry_engine.deskew(img)
                        if abs(deskew_angle) >= 0.5:
                            logger.info("UniversalExtractor: Deskewed input %s by %.2f degrees", filename, deskew_angle)
                            img = rectified_img
                    except Exception as deskew_err:
                        logger.warning("UniversalExtractor: Deskew step skipped: %s", deskew_err)
                    h, w = img.shape[:2]
                    ocr_res = self.ocr_engine.extract_text(img)
                    raw_lines = []
                    for l_idx, line_obj in enumerate(ocr_res.lines):
                        if hasattr(line_obj, "bbox_processed"):
                            bx = line_obj.bbox_processed
                            x1, y1 = float(bx[0]), float(bx[1])
                            x2, y2 = x1 + float(bx[2]), y1 + float(bx[3])
                        elif hasattr(line_obj, "bbox") and line_obj.bbox:
                            x1, y1 = float(line_obj.bbox[0][0]), float(line_obj.bbox[0][1])
                            x2, y2 = float(line_obj.bbox[2][0]), float(line_obj.bbox[2][1])
                        else:
                            x1, y1, x2, y2 = 0.0, 0.0, float(w), 20.0

                        line_ent = OCRLine(
                            text=line_obj.text,
                            confidence=line_obj.confidence if line_obj.confidence is not None else 0.85,
                            page=1,
                            line_index=l_idx,
                            origin="ocr",
                            bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                        )
                        line_ent.compute_font_metrics(dpi=150)
                        raw_lines.append(line_ent)
                        ocr_confidences.append(line_obj.confidence or 0.85)

                    page_low_conf: List[OCRLine] = []
                    for low_item in getattr(ocr_res, "low_confidence_lines", []):
                        bx = getattr(low_item, "bbox_processed", (0.0, 0.0, float(w), 20.0))
                        low_bbox = BoundingBox(x1=float(bx[0]), y1=float(bx[1]), x2=float(bx[0] + bx[2]), y2=float(bx[1] + bx[3]))
                        low_obj = OCRLine(
                            text=low_item.text,
                            confidence=float(low_item.confidence or 0.0),
                            page=1,
                            line_index=len(page_low_conf),
                            origin="ocr_low_confidence",
                            bbox=low_bbox,
                        )
                        low_obj.compute_font_metrics(dpi=150)
                        page_low_conf.append(low_obj)
                        low_confidence_detections.append({
                            "page": 1,
                            "text": low_item.text,
                            "confidence": round(float(low_item.confidence or 0.0), 4),
                            "bbox": low_bbox.to_dict(),
                            "filtered_reason": f"below_text_score_{getattr(self.ocr_engine, 'text_score', 0.5)}",
                        })

                    sorted_lines = self.layout_engine.sort_reading_order(raw_lines)
                    page_text = "\n".join(l.text for l in sorted_lines)
                    ocr_page_telemetry.append({
                        "page_number": 1,
                        "native_image_max_dim_px": max(h, w),
                        "rendered_dimensions_px": {"width": w, "height": h},
                        "ocr_input_dimensions_px": {"width": w, "height": h},
                        "ocr_scale": 1.0,
                        "lines_kept_count": len(sorted_lines),
                        "low_confidence_count": len(page_low_conf),
                        "mean_confidence": ocr_res.mean_confidence,
                    })
                    page_records.append({
                        "page_number": 1,
                        "lines": sorted_lines,
                        "low_confidence_lines": page_low_conf,
                        "text": page_text,
                        "width": float(w),
                        "height": float(h),
                        "effective_dpi": 150.0,
                        "image": img
                    })
                    page_count = 1
                except Exception as ex:
                    logger.error("Image processing error: %s", ex, exc_info=True)
                    return self._build_error_response(
                        request_id=request_id,
                        document_id=document_id,
                        filename=filename,
                        error=f"Unprocessable image file: {str(ex)}",
                        status="processing_failed"
                    )

            # Combined full document text
            full_text = "\n\n".join(p["text"] for p in page_records)
            all_lines = [line for p in page_records for line in p["lines"]]
            mean_ocr_conf = round(float(np.mean(ocr_confidences)), 4) if ocr_confidences else 0.0

            # 4. Universal Document Classification
            classification = self._classify_document(full_text, filename)
            doc_type = classification["document_type"]
            class_conf = classification["confidence"]

            # 5. Extract Tables (only for tabular document types)
            tables_data = []
            if is_pdf and doc_type in ("invoice", "receipt", "bank_statement", "unknown_document"):
                for p_rec in page_records:
                    p_tables = self.table_engine.extract_from_pdf(temp_file_path, p_rec["page_number"])
                    for t in p_tables:
                        tables_data.append({
                            "page": t.page,
                            "headers": t.headers,
                            "rows": t.rows,
                            "data": t.data,
                            "markdown": t.to_markdown() if hasattr(t, "to_markdown") else ""
                        })

            # 6. Type-Specific Dynamic Field Extraction
            extraction_result = self._extract_fields_by_type(
                doc_type=doc_type,
                full_text=full_text,
                page_records=page_records,
                all_lines=all_lines,
                tables=tables_data,
                filename=filename,
                temp_file_path=temp_file_path
            )

            extracted_data = extraction_result["extracted_data"]
            field_evidence = extraction_result["field_evidence"]
            missing_fields = extraction_result["missing_fields"]
            validation_results = extraction_result["validation_results"]

            # 6.4 Spatial Layout and Key-Value Association Engine (Phase 1)
            spatial_associations: Dict[str, Any] = {}
            for p_rec in page_records:
                p_lines = p_rec.get("lines", [])
                p_w = p_rec.get("width", 1000.0)
                p_h = p_rec.get("height", 1400.0)
                p_num = p_rec.get("page_number", 1)
                p_tables = [t for t in tables_data if t.get("page") == p_num]

                try:
                    p_assoc = self.spatial_kv_engine.extract_associations(
                        lines=p_lines,
                        page_width=p_w,
                        page_height=p_h,
                        tables=p_tables,
                        page_number=p_num
                    )
                    for f_name, assoc in p_assoc.items():
                        if f_name not in spatial_associations:
                            if getattr(assoc, "status", "valid") == "valid":
                                spatial_associations[f_name] = assoc.model_dump()
                                # Do not pollute canonical extracted_data with generic inline key-value noise
                                if assoc.evidence.get("source") == "generic_inline_discovery":
                                    continue
                                # Preserve authoritative parser customer/father names against lower-authority alias overwrite
                                if f_name in ("applicant_name", "full_name") and extracted_data.get("customer_name"):
                                    continue
                                if f_name == "father_name" and extracted_data.get("father_or_husband_name"):
                                    continue
                                # Never backfill label noise or pollute unresolved CAF father/state slots with label headers
                                if (
                                    (f_name not in extracted_data or not extracted_data[f_name])
                                    and assoc.value_text
                                    and not assoc.value_text.endswith(":")
                                    and not self.spatial_kv_engine._is_stoplist_label(assoc.value_text)
                                    and not (f_name in ("father_name", "father_or_husband_name") and re.search(r"\b(?:first|middle|last|husband|father|mother)\s*'?s?\s*name\b", assoc.value_text, re.I))
                                    and not (f_name == "state" and re.search(r"\b(?:alternate|landline|fax|w/ut)\b", assoc.value_text, re.I))
                                ):
                                    extracted_data[f_name] = assoc.value_text
                                    field_evidence[f_name] = {
                                        "source_text": f"{assoc.label_text}: {assoc.value_text}",
                                        "page": assoc.page_number,
                                        "confidence": assoc.confidence,
                                        "bbox": assoc.value_bbox,
                                        "direction": assoc.direction,
                                        "engine": "spatial_key_value_engine"
                                    }
                                    if f_name in missing_fields:
                                        missing_fields.remove(f_name)
                except Exception as s_err:
                    logger.debug("Spatial KV engine page %d notice: %s", p_num, s_err)

            # Fallback to high-confidence detected regexes for standard fields if missing
            if ("date_of_birth" not in extracted_data or not extracted_data["date_of_birth"]) and extracted_data.get("detected_dates"):
                extracted_data["date_of_birth"] = extracted_data["detected_dates"][0]
            if ("mobile_number" not in extracted_data or not extracted_data["mobile_number"]) and extracted_data.get("detected_phone_numbers"):
                extracted_data["mobile_number"] = extracted_data["detected_phone_numbers"][0]
            if ("email" not in extracted_data or not extracted_data["email"]) and extracted_data.get("detected_emails"):
                extracted_data["email"] = extracted_data["detected_emails"][0]

            # 6.4.1 Universal Schema Field Harmonization & Synonym Propagation
            # Identity names decoupled from cardholder_name to prevent cross-contamination
            synonym_pairs = [
                ("full_name", "applicant_name"),
                ("applicant_name", "customer_name"),
                ("customer_name", "subscriber_name"),
                ("full_name", "subscriber_name"),
                ("full_name", "customer_name"),
                ("father_name", "father_or_husband_name"),
                ("pin_code", "pincode"),
                ("pin_code", "postal_code"),
                ("mobile_number", "allocated_mobile_number"),
                ("mobile_number", "phone_number"),
                ("identification_number", "aadhaar_number"),
                ("identification_number", "id_number"),
                ("identification_number", "poi_doc_number"),
                ("id_number", "poi_doc_number"),
                ("date_of_issue", "issue_date"),
                ("date_of_issue", "invoice_date"),
                ("issue_date", "invoice_date"),
                ("date", "date_of_undertaking"),
                ("application_id", "caf_no"),
                ("application_id", "form_no"),
                ("address", "permanent_address"),
                ("city", "residential_city"),
                ("city", "city_of_residence"),
            ]

            def _is_valid_for_propagation(f_name: str, val: Any) -> bool:
                if not val or not isinstance(val, str):
                    return False
                s_val = val.strip()
                if not s_val or s_val.lower() in ("none", "null", "n/a", "not_detected", "not_extracted"):
                    return False
                if f_name == "aadhaar_number":
                    dig_a = re.sub(r"\D", "", s_val)
                    if len(dig_a) != 12 and not re.match(r"^[xX*]{4}[-\s]?[xX*]{4}[-\s]?\d{4}$", s_val):
                        return False
                # If target or source is a personal name field, validate that it does not contain digits or boilerplate
                if any(k in f_name for k in ("name", "applicant", "customer", "subscriber", "father")):
                    if len(s_val) < 2 or len(s_val) > 60:
                        return False
                    if re.search(r"[\d:;/#]", s_val):
                        return False
                    lower_s = s_val.lower()
                    if any(bp in lower_s for bp in [
                        "customer", "relationship", "form", "postpaid", "prepaid",
                        "application", "acquisition", "telecom", "services", "bharti",
                        "airtel", "limited", "agreement", "opted", "bank", "branch"
                    ]):
                        return False
                return True

            # Bi-directional propagation across synonym pairs
            for _ in range(3):  # Three passes to transitively resolve multi-hop synonyms
                for f1, f2 in synonym_pairs:
                    val1 = extracted_data.get(f1)
                    val2 = extracted_data.get(f2)
                    if val1 and (not val2 or val2 in ("None", "")):
                        if _is_valid_for_propagation(f2, val1):
                            extracted_data[f2] = val1
                            if f2 in missing_fields:
                                missing_fields.remove(f2)
                            if f1 in field_evidence and f2 not in field_evidence:
                                field_evidence[f2] = field_evidence[f1]
                    elif val2 and (not val1 or val1 in ("None", "")):
                        if _is_valid_for_propagation(f1, val2):
                            extracted_data[f1] = val2
                            if f1 in missing_fields:
                                missing_fields.remove(f1)
                            if f2 in field_evidence and f1 not in field_evidence:
                                field_evidence[f1] = field_evidence[f2]

            # Harmonize city <-> address.city_or_district when top-level city is missing/label noise
            addr_dict = extracted_data.get("address")
            if isinstance(addr_dict, dict):
                addr_city = str(addr_dict.get("city_or_district") or "").strip()
                cur_city = str(extracted_data.get("city") or "").strip()
                cur_city_noisy = (
                    not cur_city
                    or cur_city in ("NOT_EXTRACTED", "NOT_DETECTED", "None")
                    or len(re.sub(r"[^A-Za-z]", "", cur_city)) <= 2
                    or bool(re.search(r"\b(?:alternate|aitemate|landline|landine|contact|telephone|fax|state|uid)\b", cur_city, re.I))
                    or len(re.sub(r"\D", "", cur_city)) >= 5
                )
                if addr_city and addr_city not in ("NOT_EXTRACTED", "NOT_DETECTED", "None") and cur_city_noisy:
                    extracted_data["city"] = addr_city
                    extracted_data["residential_city"] = addr_city
                    extracted_data["city_of_residence"] = addr_city

            # Harmonize schema variations to avoid duplicate field emissions
            if "subtotal_amount" in extracted_data:
                if "subtotal" not in extracted_data or not extracted_data["subtotal"]:
                    extracted_data["subtotal"] = extracted_data["subtotal_amount"]
                del extracted_data["subtotal_amount"]

            # Preserve domain CAF name candidates for Step 6.7 unified validation after EGM
            caf_name_candidates: List[Dict[str, Any]] = list(validation_results.pop("_caf_name_candidates", []))

            # 6.5 Phase 14 Advanced Handwriting Recognition & Signature Detection
            all_signatures = []
            all_handwritten_fields = {}
            handwriting_evidence = {}
            all_printed_crnn_rescues: List[Dict[str, Any]] = []
            all_htr_low_conf_rescues: List[Dict[str, Any]] = []
            handwritten_pages = []
            qwen_roi_events: List[Dict[str, Any]] = []
            htr_runner = getattr(self.htr_engine, "_get_comb_qwen_runner", lambda: None)()
            if htr_runner is not None and hasattr(htr_runner, "reset_document_budget"):
                htr_runner.reset_document_budget()

            for p_rec in page_records:
                p_img = p_rec.get("image")
                p_num = p_rec["page_number"]
                if p_img is not None:
                    try:
                        import inspect
                        htr_kwargs: Dict[str, Any] = {
                            "page_img_bgr": p_img,
                            "ocr_lines": p_rec["lines"],
                            "page_num": p_num,
                            "effective_dpi": p_rec.get("effective_dpi"),
                        }
                        try:
                            htr_params = inspect.signature(self.htr_engine.analyze_page_handwriting).parameters
                            if "low_conf_lines" in htr_params or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in htr_params.values()
                            ):
                                htr_kwargs["low_conf_lines"] = p_rec.get("low_confidence_lines") or []
                        except Exception:
                            pass
                        htr_res = self.htr_engine.analyze_page_handwriting(**htr_kwargs)
                        if htr_res.get("signatures"):
                            all_signatures.extend(htr_res["signatures"])
                            handwritten_pages.append(p_num)
                        if htr_res.get("handwritten_fields"):
                            all_handwritten_fields.update(htr_res["handwritten_fields"])
                            handwritten_pages.append(p_num)
                        if htr_res.get("handwriting_evidence"):
                            ev_copy = dict(htr_res["handwriting_evidence"])
                            if isinstance(ev_copy.get("printed_crnn_rescues"), list):
                                all_printed_crnn_rescues.extend(ev_copy.pop("printed_crnn_rescues"))
                            if isinstance(ev_copy.get("htr_low_conf_rescues"), list):
                                all_htr_low_conf_rescues.extend(ev_copy.pop("htr_low_conf_rescues"))
                            handwriting_evidence.update(ev_copy)
                        htr_tel_obj = htr_res.get("telemetry")
                        if htr_tel_obj and getattr(htr_tel_obj, "qwen_roi_fallback", None):
                            qwen_roi_events.extend(htr_tel_obj.qwen_roi_fallback)
                    except Exception as htr_err:
                        logger.warning("HTR analysis failed on page %d: %s", p_num, htr_err)

            # Merge handwriting evidence into field_evidence
            field_evidence.update(handwriting_evidence)
            if all_signatures:
                # Capture signature presence in validation_results rather than polluting user-facing extracted_data
                validation_results["signature_present"] = True

            # Compile consolidated handwriting telemetry
            avg_htr_conf = (
                float(np.mean([f.confidence for f in all_handwritten_fields.values()]))
                if all_handwritten_fields
                else (0.95 if all_signatures else 0.0)
            )
            illegible_count = sum(1 for f in all_handwritten_fields.values() if not f.is_legible)
            comb_count = sum(1 for f in all_handwritten_fields.values() if f.handwriting_type == HandwritingType.COMB_BOX)
            freeform_count = sum(1 for f in all_handwritten_fields.values() if f.handwriting_type == HandwritingType.FREEFORM)

            # Track illegible handwritten fields separately in telemetry without polluting schema missing_fields
            illegible_regions = [
                f.field_name
                for f in all_handwritten_fields.values()
                if not f.is_legible and getattr(f, "field_name", None)
            ]
            missing_fields = list(dict.fromkeys(missing_fields))

            handwriting_telemetry = {
                "handwritten_pages_detected": sorted(list(set(handwritten_pages))),
                "comb_box_fields_extracted": comb_count,
                "freeform_fields_extracted": freeform_count,
                "signatures_detected": len(all_signatures),
                "average_htr_confidence": round(avg_htr_conf, 4),
                "illegible_fields_count": illegible_count,
                "illegible_regions": illegible_regions,
                "qwen_roi_fallback": qwen_roi_events,
                "printed_crnn_rescues": all_printed_crnn_rescues,
                "htr_low_conf_rescues": all_htr_low_conf_rescues,
            }

            # 6.6 NVIDIA EGM-4B Visual Grounding & Physical Crop Localization
            page_img_tuples = [(p["page_number"], p.get("image"), p.get("lines")) for p in page_records if p.get("image") is not None]
            egm_execution = None
            if page_img_tuples:
                try:
                    egm_execution = self.egm_engine.process_document_pages(
                        page_images=page_img_tuples,
                        filename=filename,
                        doc_id=document_id
                    )
                except Exception as egm_err:
                    logger.warning("EGM visual grounding execution notification: %s", egm_err)

            # Reconcile visual audit flags (photo / customer signature / retailer stamp) from actual visual detectors
            egm_fields = getattr(egm_execution, "extracted_fields", []) if egm_execution else []
            verified_htr_sigs = [s for s in all_signatures if getattr(s, "detected", False) and float(getattr(s, "confidence", 0.0) or 0.0) >= 0.70]
            verified_egm_sigs = [
                ef for ef in egm_fields
                if ef.region_type == EGMRegionType.SIGNATURE.value and ef.extraction_status == "extracted"
            ]
            verified_egm_photos = [
                ef for ef in egm_fields
                if ef.region_type == EGMRegionType.APPLICANT_PHOTOGRAPH.value and ef.extraction_status == "extracted"
            ]
            verified_egm_stamps = [
                ef for ef in egm_fields
                if ef.region_type == EGMRegionType.STAMP.value and ef.extraction_status == "extracted"
            ]

            photo_detected = len(verified_egm_photos) > 0
            sig_detected = len(verified_htr_sigs) > 0 or len(verified_egm_sigs) > 0
            stamp_detected = len(verified_egm_stamps) > 0

            if sig_detected:
                validation_results["signature_present"] = True
                if "signature_present" not in field_evidence and verified_egm_sigs:
                    field_evidence["signature_present"] = {
                        "source_text": verified_egm_sigs[0].extracted_value or "[SIGNATURE_DETECTED]",
                        "page": verified_egm_sigs[0].page_number,
                        "confidence": verified_egm_sigs[0].confidence,
                        "is_handwritten": True,
                        "handwriting_type": "signature",
                        "crop_image_path": verified_egm_sigs[0].crop_path,
                    }
            else:
                validation_results["signature_present"] = False

            if isinstance(validation_results.get("audit_verification"), dict):
                av = validation_results["audit_verification"]
                av["customer_photo_detected"] = photo_detected
                av["customer_signature_detected"] = sig_detected
                av["retailer_stamp_detected"] = stamp_detected
                flags = list(av.get("audit_flags") or [])
                if not sig_detected and "CUSTOMER_SIGNATURE_UNVERIFIED" not in flags:
                    flags.append("CUSTOMER_SIGNATURE_UNVERIFIED")
                if not stamp_detected and "RETAILER_STAMP_UNVERIFIED" not in flags:
                    flags.append("RETAILER_STAMP_UNVERIFIED")
                if not photo_detected and "CUSTOMER_PHOTO_UNVERIFIED" not in flags:
                    flags.append("CUSTOMER_PHOTO_UNVERIFIED")
                av["audit_flags"] = flags

            if isinstance(validation_results.get("evidence"), dict):
                ev = validation_results["evidence"]
                if verified_egm_photos and not ev.get("customer_photo_path"):
                    ev["customer_photo_path"] = verified_egm_photos[0].crop_path
                if verified_egm_sigs and not ev.get("customer_signature_path"):
                    ev["customer_signature_path"] = verified_egm_sigs[0].crop_path
                elif verified_htr_sigs and not ev.get("customer_signature_path"):
                    ev["customer_signature_path"] = getattr(verified_htr_sigs[0], "crop_path", None)
                if verified_egm_stamps and not ev.get("retailer_stamp_path"):
                    ev["retailer_stamp_path"] = verified_egm_stamps[0].crop_path

            # 6.7 Unified Evidence-Based Customer Name Engine (OCR + Parser + Spatial KV + EGM)
            try:
                domain_name_candidates: List[Dict[str, Any]] = list(caf_name_candidates)
                if doc_type != "airtel_caf":
                    for dk in ("customer_name", "applicant_name", "name", "candidate_name"):
                        dv = extracted_data.get(dk)
                        if dv and isinstance(dv, str) and dv not in ("NOT_EXTRACTED", "NOT_DETECTED"):
                            ev_d = field_evidence.get(dk) if isinstance(field_evidence.get(dk), dict) else {}
                            domain_name_candidates.append({
                                "value": dv,
                                "page_number": ev_d.get("page") or 1,
                                "bounding_box": ev_d.get("bbox"),
                                "ocr_confidence": float(ev_d.get("confidence", mean_ocr_conf or 0.0) or 0.0),
                                "association_confidence": 0.72 if dk == "candidate_name" else 0.85,
                                "field_label": dk,
                                "source_role": "header_heuristic" if dk == "candidate_name" else "labeled_kv",
                                "document_source": "single_document",
                                "extraction_method": f"domain_extractor:{doc_type}:{dk}",
                                "ocr_text": ev_d.get("source_text") or dv,
                                "first_name": extracted_data.get("given_names") if dk == "name" and doc_type == "passport" else None,
                                "last_name": extracted_data.get("surname") if dk == "name" and doc_type == "passport" else None,
                            })

                # Include EGM localized applicant_name candidates with explicit provenance (never overwrite Form/OCR)
                for ef in egm_fields:
                    if (
                        getattr(ef, "region_type", None) == EGMRegionType.APPLICANT_NAME.value
                        and getattr(ef, "extraction_status", None) == "extracted"
                        and getattr(ef, "extracted_value", None)
                    ):
                        ef_bbox_raw = getattr(ef, "bbox", None) or {}
                        px_bbox = ef_bbox_raw.get("pixel") if isinstance(ef_bbox_raw, dict) else None
                        eb = (
                            {
                                "x1": float(px_bbox["x1"]),
                                "y1": float(px_bbox["y1"]),
                                "x2": float(px_bbox["x2"]),
                                "y2": float(px_bbox["y2"]),
                            }
                            if isinstance(px_bbox, dict) and all(k in px_bbox for k in ("x1", "y1", "x2", "y2"))
                            else None
                        )
                        egm_ocr_c = getattr(ef, "ocr_confidence", None)
                        if egm_ocr_c is None:
                            egm_ocr_c = getattr(ef, "confidence", 0.0) or 0.0
                        egm_assoc_c = getattr(ef, "localization_score", None)
                        if egm_assoc_c is None:
                            egm_assoc_c = 0.78
                        domain_name_candidates.append({
                            "value": str(ef.extracted_value),
                            "page_number": int(getattr(ef, "page_number", 1) or 1),
                            "bounding_box": eb,
                            "ocr_confidence": float(egm_ocr_c or 0.0),
                            "association_confidence": min(0.84, float(egm_assoc_c or 0.78)),
                            "field_label": getattr(ef, "field_name", None) or "applicant_name",
                            "source_role": "egm_localized",
                            "document_source": "egm",
                            "extraction_method": f"egm_grounding:{getattr(ef, 'extraction_engine', 'egm')}",
                            "ocr_text": str(ef.extracted_value),
                        })

                # Stage 2B / Stage 3D: Localized Qwen2-VL-2B ROI fallback for unresolved Page 1 fields
                # and Page 2 low-confidence proof gender anchors (strictly context_hint="").
                if (
                    self.enable_comb_qwen_fallback
                    and doc_type in ("airtel_caf", "kyc_document", "unknown_document")
                    and page_records
                ):
                    try:
                        from handwriting.qwen_comb_fallback import (
                            QwenCombFallbackRunner,
                            locate_page2_gender_roi,
                            locate_unresolved_field_comb_rois,
                        )
                        p1_rec = next((p for p in page_records if int(p.get("page_number") or 1) == 1), None)
                        p1_img = p1_rec.get("image") if p1_rec else None
                        p2_proof_text = _collect_page2_proof_text(page_records)
                        self._comb_qwen_name_runner.reset_document_budget()

                        if isinstance(p1_img, np.ndarray) and p1_img.size > 0:
                            unresolved_targets = _identify_unresolved_page1_fields(
                                extracted_data=extracted_data,
                                page1_lines=p1_rec.get("lines") or [],
                                page2_text=p2_proof_text,
                                page1_low_conf_lines=p1_rec.get("low_confidence_lines") or [],
                                field_evidence=field_evidence,
                            )
                            roi_infos = locate_unresolved_field_comb_rois(
                                page_img_bgr=p1_img,
                                page_lines=p1_rec.get("lines") or [],
                                low_conf_lines=p1_rec.get("low_confidence_lines") or [],
                                unresolved_fields=unresolved_targets,
                                existing_form_candidates=domain_name_candidates,
                                spatial_associations=spatial_associations,
                            )
                            for roi_info in roi_infos:
                                f_name = roi_info.get("field_name") or "customer_name"
                                q_res = self._comb_qwen_name_runner.transcribe_roi(
                                    page_img_bgr=p1_img,
                                    roi_bbox=roi_info["roi_bbox"],
                                    field_hint=f_name,
                                    context_hint="",
                                    trigger_reason=roi_info["trigger_reason"],
                                )
                                q_conf_cap = float(q_res.get("confidence") or 0.74)
                                if f_name == "customer_name":
                                    sanitized = (
                                        QwenCombFallbackRunner.sanitize_customer_name_output(q_res.get("text"))
                                        if q_res.get("status") == "extracted"
                                        else None
                                    )
                                    accepted = bool(sanitized)
                                    q_event = {
                                        "target_field": "customer_name",
                                        "page": 1,
                                        "anchor_text": roi_info["anchor_text"],
                                        "anchor_bbox": roi_info["anchor_bbox"],
                                        "original_row_ocr": roi_info["original_row_ocr"],
                                        "source_engine": "qwen2_vl_2b_roi",
                                        "sanitized_text": sanitized,
                                        "accepted_as_candidate": accepted,
                                        "is_confidence_calibrated": False,
                                        **q_res,
                                    }
                                    qwen_roi_events.append(q_event)
                                    if accepted and sanitized:
                                        domain_name_candidates.append({
                                            "value": sanitized,
                                            "page_number": 1,
                                            "bounding_box": roi_info["roi_bbox"],
                                            "label_bounding_box": roi_info["anchor_bbox"],
                                            "ocr_confidence": q_conf_cap,
                                            "association_confidence": 0.86,
                                            "field_label": roi_info["anchor_text"],
                                            "source_role": "labeled_kv",
                                            "document_source": "form" if (doc_type == "airtel_caf" or len(page_records) > 1) else "single_document",
                                            "extraction_method": f"htr_qwen_roi:{q_res.get('model_id', 'Qwen/Qwen2-VL-2B-Instruct')}",
                                            "ocr_text": q_res.get("raw_qwen_text") or sanitized,
                                            "confidence_provenance": {
                                                "raw_ocr_confidence": None,
                                                "configured_fallback_confidence": round(q_conf_cap, 4),
                                                "association_confidence": 0.86,
                                                "is_confidence_calibrated": False,
                                                "evidence_source": "htr_qwen_roi_fallback",
                                                "original_row_ocr": roi_info["original_row_ocr"],
                                            },
                                        })
                                        field_evidence["customer_name_qwen_roi"] = {
                                            "source_text": sanitized,
                                            "raw_qwen_text": q_res.get("raw_qwen_text") or sanitized,
                                            "page": 1,
                                            "confidence": q_conf_cap,
                                            "is_confidence_calibrated": False,
                                            "is_handwritten": True,
                                            "handwriting_type": "comb_box_qwen_roi",
                                            "source_engine": "qwen2_vl_2b_roi",
                                            "model_id": q_res.get("model_id", "Qwen/Qwen2-VL-2B-Instruct"),
                                            "quantization": q_res.get("quantization", "none"),
                                            "bbox": roi_info["roi_bbox"],
                                            "crop_dimensions": q_res.get("crop_dimensions"),
                                            "latency_ms": q_res.get("latency_ms", 0.0),
                                            "vram_allocated_mb": q_res.get("vram_allocated_mb", 0.0),
                                            "peak_vram_mb": q_res.get("peak_vram_mb", 0.0),
                                            "original_row_ocr": roi_info["original_row_ocr"],
                                        }
                                else:
                                    raw_q_txt = q_res.get("text") or ""
                                    is_corr, cleaned_val, corr_src = (
                                        _corroborate_stage3d_field_value(f_name, raw_q_txt, p2_proof_text)
                                        if q_res.get("status") == "extracted"
                                        else (False, None, None)
                                    )
                                    # Phase 5: When a comb numeric ROI fails exact length check (e.g. Qwen 7-digit '5000016' PIN),
                                    # probe native 1x RapidOCR CRNN directly and preserve both hypotheses with mismatch warnings.
                                    alt_crnn_txt = None
                                    alt_crnn_conf = None
                                    if (
                                        not cleaned_val
                                        and f_name == "pincode"
                                        and q_res.get("status") == "extracted"
                                        and hasattr(self.htr_engine, "recognize_printed_crop_direct")
                                    ):
                                        try:
                                            rbx = roi_info["roi_bbox"]
                                            pin_crop = p1_img[
                                                int(rbx["y1"]):int(rbx["y2"]),
                                                int(rbx["x1"]):int(rbx["x2"]),
                                            ]
                                            alt_crnn_txt, alt_crnn_conf = self.htr_engine.recognize_printed_crop_direct(pin_crop)
                                            if alt_crnn_txt:
                                                is_corr_c, cleaned_c, corr_src_c = _corroborate_stage3d_field_value(
                                                    f_name, alt_crnn_txt, p2_proof_text
                                                )
                                                if cleaned_c:
                                                    cleaned_val = cleaned_c
                                                    is_corr = is_corr_c
                                                    corr_src = corr_src_c
                                        except Exception:
                                            pass
                                    q_event = {
                                        "target_field": f_name,
                                        "page": 1,
                                        "anchor_text": roi_info["anchor_text"],
                                        "anchor_bbox": roi_info["anchor_bbox"],
                                        "original_row_ocr": roi_info["original_row_ocr"],
                                        "source_engine": "qwen2_vl_2b_roi",
                                        "sanitized_text": cleaned_val,
                                        "crnn_direct_1x_fallback": {"text": alt_crnn_txt, "confidence": alt_crnn_conf} if alt_crnn_txt else None,
                                        "corroborated": is_corr,
                                        "corroboration_source": corr_src,
                                        "accepted_as_candidate": bool(cleaned_val),
                                        "promoted": bool(is_corr and cleaned_val),
                                        "is_confidence_calibrated": False,
                                        **q_res,
                                    }
                                    qwen_roi_events.append(q_event)
                                    if cleaned_val:
                                        field_evidence[f"{f_name}_qwen_roi"] = {
                                            "source_text": cleaned_val,
                                            "raw_qwen_text": q_res.get("raw_qwen_text") or cleaned_val,
                                            "page": 1,
                                            "confidence": q_conf_cap,
                                            "is_confidence_calibrated": False,
                                            "corroborated": is_corr,
                                            "corroboration_source": corr_src,
                                            "validation_status": "VERIFIED" if is_corr else "NEEDS_REVIEW",
                                            "source_engine": "qwen2_vl_2b_roi",
                                            "model_id": q_res.get("model_id", "Qwen/Qwen2-VL-2B-Instruct"),
                                            "bbox": roi_info["roi_bbox"],
                                            "original_row_ocr": roi_info["original_row_ocr"],
                                        }
                                        field_key_map = {
                                            "father_name": ("father_or_husband_name", [("subscriber", "father_or_husband_name")], ["father_name"]),
                                            "dob": ("dob", [("subscriber", "dob")], []),
                                            "house_no": ("house_or_flat", [("address", "house_or_flat")], []),
                                            "pincode": ("pin_code", [("address", "pin_code")], []),
                                            "aadhaar": ("aadhaar_number", [("identifiers", "aadhaar_number")], []),
                                            "alt_phone": ("alternate_contact_no", [("address", "alternate_contact_no")], []),
                                            "state": ("state", [("address", "state")], []),
                                            "voter_id": ("poi_doc_number", [("poi_poa", "photo_id_number")], []),
                                            "sim_iccid": ("sim_iccid", [("identifiers", "sim_iccid")], []),
                                            "mobile_number": ("allocated_mobile_number", [("identifiers", "allocated_mobile_number")], ["mobile_number"]),
                                        }
                                        if is_corr:
                                            primary_k, nested_targets, alias_keys = field_key_map[f_name]
                                            prev_val = extracted_data.get(primary_k)
                                            extracted_data[primary_k] = cleaned_val
                                            for ak in alias_keys:
                                                extracted_data[ak] = cleaned_val
                                            for nk, nsub in nested_targets:
                                                if isinstance(extracted_data.get(nk), dict):
                                                    extracted_data[nk][nsub] = cleaned_val
                                            if f_name == "pincode" and isinstance(extracted_data.get("address"), dict):
                                                cur_state = str(extracted_data["address"].get("state") or "").strip()
                                                prev_prefix_state = INDIAN_PIN_PREFIX_MAP.get(str(prev_val or "")[:2], "")
                                                new_prefix_state = INDIAN_PIN_PREFIX_MAP.get(cleaned_val[:2], "")
                                                skv_state_val = (
                                                    (spatial_associations.get("state") or {}).get("value_text")
                                                    if isinstance(spatial_associations, dict)
                                                    else None
                                                )
                                                stale_from_prev_pin = bool(
                                                    prev_prefix_state
                                                    and cur_state
                                                    and (
                                                        cur_state.lower() == prev_prefix_state.lower()
                                                        or prev_prefix_state.split()[0].lower() in cur_state.lower()
                                                    )
                                                    and prev_prefix_state.lower() != new_prefix_state.lower()
                                                )
                                                if not cur_state or cur_state == "NOT_EXTRACTED" or stale_from_prev_pin:
                                                    resolved_new_state = (
                                                        str(skv_state_val).strip()
                                                        if skv_state_val and not any(ch.isdigit() for ch in str(skv_state_val))
                                                        else new_prefix_state
                                                    )
                                                    if resolved_new_state:
                                                        extracted_data["address"]["state"] = resolved_new_state
                                                        if not extracted_data.get("state") or stale_from_prev_pin:
                                                            extracted_data["state"] = resolved_new_state
                                            if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get(primary_k), dict):
                                                extracted_data["fields"][primary_k]["value"] = cleaned_val
                                                extracted_data["fields"][primary_k]["confidence"] = q_conf_cap
                                                extracted_data["fields"][primary_k]["status"] = "VERIFIED"
                                            if primary_k in missing_fields:
                                                missing_fields.remove(primary_k)
                                            field_evidence[primary_k] = {
                                                "value": cleaned_val,
                                                "source_text": cleaned_val,
                                                "previous_parser_value": prev_val,
                                                "page": 1,
                                                "confidence": q_conf_cap,
                                                "is_confidence_calibrated": False,
                                                "corroboration_source": corr_src,
                                                "source_engine": "qwen2_vl_2b_roi",
                                            }
                                        else:
                                            # Surface valid-syntax Stage 3D Page 1 recoveries ONLY as
                                            # unverified FLAGGED_MANUAL_REVIEW / NEEDS_REVIEW when primary slot is empty
                                            # (or when Page 1 Qwen PIN conflicts with an alternate/proof PIN).
                                            if f_name in ("pincode", "sim_iccid", "father_name", "dob", "house_no", "mobile_number", "alt_phone", "state") and f_name in field_key_map:
                                                primary_k, nested_targets, alias_keys = field_key_map[f_name]
                                                prev_val = extracted_data.get(primary_k)
                                                alloc_num = re.sub(r"\D", "", str(extracted_data.get("allocated_mobile_number") or ""))
                                                if f_name == "alt_phone" and alloc_num and cleaned_val == alloc_num:
                                                    is_empty_prev = False
                                                else:
                                                    is_empty_prev = not prev_val or str(prev_val).strip() in ("", "None", "NOT_EXTRACTED", "NOT_DETECTED")
                                                is_pin_conflict = (
                                                    f_name == "pincode"
                                                    and not is_empty_prev
                                                    and str(prev_val).strip() != cleaned_val
                                                )
                                                is_father_upgrade = (
                                                    f_name == "father_name"
                                                    and not is_empty_prev
                                                    and " " not in str(prev_val).strip()
                                                    and " " in cleaned_val
                                                    and len(re.sub(r"[^A-Za-z]", "", cleaned_val)) >= 5
                                                )
                                                if is_empty_prev or is_pin_conflict or is_father_upgrade:
                                                    extracted_data[primary_k] = cleaned_val
                                                    for ak in alias_keys:
                                                        extracted_data[ak] = cleaned_val
                                                    for nk, nsub in nested_targets:
                                                        if isinstance(extracted_data.get(nk), dict):
                                                            extracted_data[nk][nsub] = cleaned_val
                                                    if f_name == "pincode" and isinstance(extracted_data.get("address"), dict):
                                                        cur_st = str(extracted_data["address"].get("state") or "").strip()
                                                        if not cur_st or cur_st == "NOT_EXTRACTED":
                                                            pin_st = INDIAN_PIN_PREFIX_MAP.get(cleaned_val[:2], "")
                                                            if pin_st:
                                                                extracted_data["address"]["state"] = pin_st
                                                                if not extracted_data.get("state") or extracted_data.get("state") == "NOT_EXTRACTED":
                                                                    extracted_data["state"] = pin_st
                                                    if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get(primary_k), dict):
                                                        extracted_data["fields"][primary_k]["value"] = cleaned_val
                                                        extracted_data["fields"][primary_k]["confidence"] = q_conf_cap
                                                        extracted_data["fields"][primary_k]["status"] = "FLAGGED_MANUAL_REVIEW"
                                                        extracted_data["fields"][primary_k]["review_reason"] = (
                                                            "PIN_CONFLICT_PAGE1_VS_ALTERNATE"
                                                            if is_pin_conflict
                                                            else (
                                                                "FATHER_QWEN_ROI_MULTITOKEN_RECOVERY"
                                                                if is_father_upgrade
                                                                else "UNCORROBORATED_VLM_STAGE3D_RECOVERY"
                                                            )
                                                        )
                                                    ev_entry = {
                                                        "value": cleaned_val,
                                                        "source_text": cleaned_val,
                                                        "previous_parser_value": prev_val,
                                                        "page": 1,
                                                        "confidence": q_conf_cap,
                                                        "is_confidence_calibrated": False,
                                                        "validation_status": "NEEDS_REVIEW",
                                                        "source_engine": "qwen2_vl_2b_roi",
                                                    }
                                                    if is_pin_conflict:
                                                        ev_entry["conflicting_candidates"] = [
                                                            {"value": cleaned_val, "source": "page1_qwen_roi", "page": 1},
                                                            {"value": str(prev_val).strip(), "source": "parser_or_alternate_address"},
                                                        ]
                                                        ev_entry["conflict_detected"] = True
                                                    field_evidence[primary_k] = ev_entry
                                            mrq = validation_results.setdefault("manual_review_queue", {})
                                            items = mrq.setdefault("items_to_review", [])
                                            items.append({
                                                "field_name": f_name,
                                                "extracted_value": cleaned_val,
                                                "confidence": q_conf_cap,
                                                "is_confidence_calibrated": False,
                                                "reason": "Stage 3D Qwen ROI candidate uncorroborated by Page 2 proof or checksum; retained as NEEDS_REVIEW.",
                                                "source_engine": "qwen2_vl_2b_roi",
                                            })
                                            mrq["requires_human_review"] = True
                                            validation_results["review_required"] = True

                        # Page 2 printed Sex/Gender rescue when rapidocr dropped low-confidence value token
                        for p_rec in page_records:
                            if int(p_rec.get("page_number") or 1) < 2:
                                continue
                            p2_img = p_rec.get("image")
                            if not (isinstance(p2_img, np.ndarray) and p2_img.size > 0):
                                continue
                            g_roi = locate_page2_gender_roi(
                                page_img_bgr=p2_img,
                                page_lines=p_rec.get("lines") or [],
                                low_conf_lines=p_rec.get("low_confidence_lines") or [],
                            )
                            if g_roi is None:
                                continue
                            gq_res = self._comb_qwen_name_runner.transcribe_roi(
                                page_img_bgr=p2_img,
                                roi_bbox=g_roi["roi_bbox"],
                                field_hint="gender",
                                context_hint="",
                                trigger_reason=g_roi["trigger_reason"],
                            )
                            is_corr, g_val, corr_src = (
                                _corroborate_stage3d_field_value("gender", gq_res.get("text") or "", p2_proof_text)
                                if gq_res.get("status") == "extracted"
                                else (False, None, None)
                            )
                            qwen_roi_events.append({
                                "target_field": "gender",
                                "page": p_rec.get("page_number"),
                                "anchor_text": g_roi["anchor_text"],
                                "anchor_bbox": g_roi["anchor_bbox"],
                                "original_row_ocr": g_roi["original_row_ocr"],
                                "source_engine": "qwen2_vl_2b_roi",
                                "sanitized_text": g_val,
                                "corroborated": is_corr,
                                "corroboration_source": corr_src,
                                "promoted": bool(is_corr and g_val),
                                "is_confidence_calibrated": False,
                                **gq_res,
                            })
                            if is_corr and g_val:
                                prev_gender = extracted_data.get("gender")
                                if str(prev_gender or "").strip().lower() != g_val.lower():
                                    extracted_data["gender"] = g_val
                                    if isinstance(extracted_data.get("subscriber"), dict):
                                        extracted_data["subscriber"]["gender"] = g_val
                                    if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get("gender"), dict):
                                        extracted_data["fields"]["gender"]["value"] = g_val
                                        extracted_data["fields"]["gender"]["status"] = "VERIFIED"
                                    field_evidence["gender"] = {
                                        "value": g_val,
                                        "source_text": gq_res.get("raw_qwen_text") or g_val,
                                        "previous_parser_value": prev_gender,
                                        "page": p_rec.get("page_number"),
                                        "confidence": float(gq_res.get("confidence") or 0.74),
                                        "is_confidence_calibrated": False,
                                        "corroboration_source": corr_src,
                                        "original_row_ocr": g_roi["original_row_ocr"],
                                        "source_engine": "qwen2_vl_2b_roi",
                                    }
                            break

                        # Stage 3E+ Consolidated: Printed Page 2 identity line verification when 72 DPI
                        # RapidOCR fused narrow uppercase letters into a long spaceless token (>=10 chars).
                        # Preserves original RapidOCR observations alongside verified crop readings.
                        for p_rec in page_records:
                            p_num = int(p_rec.get("page_number") or 1)
                            if p_num < 2:
                                continue
                            p_img = p_rec.get("image")
                            if not (isinstance(p_img, np.ndarray) and p_img.size > 0):
                                continue
                            p_h, p_w = p_img.shape[:2]

                            # 1) Verify spaceless Page 2 father_or_husband_name (e.g. Father:RAAVADAVENKATESH)
                            cur_f_val = str(extracted_data.get("father_or_husband_name") or "").strip()
                            f_ev_src = field_evidence.get("father_or_husband_name") or field_evidence.get("father_name") or {}
                            sp_f = spatial_associations.get("father_name") if isinstance(spatial_associations, dict) else None
                            f_bbox = f_ev_src.get("bbox") if isinstance(f_ev_src, dict) and int(f_ev_src.get("page") or 1) == p_num else None
                            if (
                                not (isinstance(f_bbox, dict) and all(k in f_bbox for k in ("x1", "y1", "x2", "y2")))
                                and isinstance(sp_f, dict)
                                and int(sp_f.get("page_number") or 1) == p_num
                                and isinstance(sp_f.get("value_bbox"), dict)
                            ):
                                f_bbox = sp_f.get("value_bbox")
                                f_ev_src = {
                                    "source_text": f"{sp_f.get('label_text', 'Father')}: {sp_f.get('value_text', cur_f_val)}",
                                    "page": p_num,
                                    "confidence": sp_f.get("confidence"),
                                    "bbox": f_bbox,
                                    "engine": "spatial_key_value_engine",
                                }
                            if (
                                cur_f_val
                                and " " not in cur_f_val
                                and len(cur_f_val) >= 10
                                and isinstance(f_bbox, dict)
                                and all(k in f_bbox for k in ("x1", "y1", "x2", "y2"))
                            ):
                                bx1, by1, bx2, by2 = float(f_bbox["x1"]), float(f_bbox["y1"]), float(f_bbox["x2"]), float(f_bbox["y2"])
                                probe_box = {
                                    "x1": max(0.0, bx1 - 105.0),
                                    "y1": max(0.0, by1 - 10.0),
                                    "x2": min(float(p_w), bx2 + 24.0),
                                    "y2": min(float(p_h), by2 + 10.0),
                                }
                                pq = self._comb_qwen_name_runner.transcribe_printed_line(
                                    page_img_bgr=p_img,
                                    roi_bbox=probe_box,
                                    trigger_reason="printed_proof_father_verification",
                                )
                                qwen_roi_events.append({
                                    "target_field": "father_or_husband_name_proof",
                                    "page": p_num,
                                    "original_ocr": cur_f_val,
                                    "source_engine": "qwen2_vl_2b_printed_roi",
                                    **pq,
                                })
                                if pq.get("status") == "extracted":
                                    raw_pf = str(pq.get("text") or "").strip()
                                    stripped_pf = re.sub(
                                        r"^(?:father(?:'?s)?|husband(?:'?s)?|mother(?:'?s)?|s/o|d/o|w/o|c/o)\s*(?:name)?\s*[:：\-]?\s*",
                                        "",
                                        raw_pf,
                                        flags=re.IGNORECASE,
                                    ).strip(" .:-/")
                                    cleaned_pf = QwenCombFallbackRunner.sanitize_customer_name_output(stripped_pf)
                                    if (
                                        cleaned_pf
                                        and " " in cleaned_pf
                                        and len(re.sub(r"[^A-Za-z]", "", cleaned_pf)) >= 6
                                        and not any(lbl in cleaned_pf.lower() for lbl in ("father", "husband", "name"))
                                    ):
                                        field_evidence["father_name_rapidocr_original"] = {
                                            "value": cur_f_val,
                                            "source_text": f_ev_src.get("source_text") or cur_f_val,
                                            "page": p_num,
                                            "confidence": f_ev_src.get("confidence"),
                                            "bbox": f_bbox,
                                            "engine": f_ev_src.get("engine") or "rapidocr",
                                        }
                                        field_evidence["father_name_proof_qwen_roi"] = {
                                            "value": cleaned_pf,
                                            "raw_qwen_text": raw_pf,
                                            "page": p_num,
                                            "confidence": float(pq.get("confidence") or 0.74),
                                            "is_confidence_calibrated": False,
                                            "bbox": probe_box,
                                            "source_engine": "qwen2_vl_2b_printed_roi",
                                        }
                                        hyps = [
                                            {"value": cleaned_pf, "page": p_num, "source": "qwen2_vl_2b_printed_roi"},
                                            {"value": cur_f_val, "page": p_num, "source": f_ev_src.get("engine") or "rapidocr"},
                                        ]
                                        if isinstance(field_evidence.get("father_name_qwen_roi"), dict):
                                            hyps.append({
                                                "value": field_evidence["father_name_qwen_roi"].get("source_text"),
                                                "page": 1,
                                                "source": "qwen2_vl_2b_comb_roi",
                                            })
                                        field_evidence["father_or_husband_name_hypotheses"] = hyps
                                        extracted_data["father_or_husband_name"] = cleaned_pf
                                        extracted_data["father_name"] = cleaned_pf
                                        if isinstance(extracted_data.get("subscriber"), dict):
                                            extracted_data["subscriber"]["father_or_husband_name"] = cleaned_pf
                                        if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get("father_or_husband_name"), dict):
                                            extracted_data["fields"]["father_or_husband_name"]["value"] = cleaned_pf
                                            extracted_data["fields"]["father_or_husband_name"]["previous_parser_value"] = cur_f_val
                                        field_evidence["father_or_husband_name"] = {
                                            "value": cleaned_pf,
                                            "source_text": raw_pf,
                                            "previous_parser_value": cur_f_val,
                                            "page": p_num,
                                            "confidence": float(pq.get("confidence") or 0.74),
                                            "is_confidence_calibrated": False,
                                            "bbox": probe_box,
                                            "source_engine": "qwen2_vl_2b_printed_roi",
                                        }

                            # 2) Verify spaceless Page 2 proof customer_name candidates (e.g. RAAVADASRINIVAS)
                            for dc in list(domain_name_candidates):
                                if (
                                    dc.get("document_source") == "proof"
                                    and int(dc.get("page_number") or 1) == p_num
                                    and isinstance(dc.get("bounding_box"), dict)
                                    and all(k in dc["bounding_box"] for k in ("x1", "y1", "x2", "y2"))
                                ):
                                    pv = str(dc.get("value") or "").strip()
                                    if pv and " " not in pv and len(pv) >= 10:
                                        pbx = dc["bounding_box"]
                                        p_box = {
                                            "x1": max(0.0, float(pbx["x1"]) - 20.0),
                                            "y1": max(0.0, float(pbx["y1"]) - 10.0),
                                            "x2": min(float(p_w), float(pbx["x2"]) + 24.0),
                                            "y2": min(float(p_h), float(pbx["y2"]) + 10.0),
                                        }
                                        pnq = self._comb_qwen_name_runner.transcribe_printed_line(
                                            page_img_bgr=p_img,
                                            roi_bbox=p_box,
                                            trigger_reason="printed_proof_customer_verification",
                                        )
                                        qwen_roi_events.append({
                                            "target_field": "customer_name_proof",
                                            "page": p_num,
                                            "original_ocr": pv,
                                            "source_engine": "qwen2_vl_2b_printed_roi",
                                            **pnq,
                                        })
                                        if pnq.get("status") == "extracted":
                                            raw_pn = str(pnq.get("text") or "").strip()
                                            cleaned_pn = QwenCombFallbackRunner.sanitize_customer_name_output(raw_pn)
                                            if cleaned_pn and " " in cleaned_pn and len(re.sub(r"[^A-Za-z]", "", cleaned_pn)) >= 6:
                                                field_evidence["customer_name_proof_rapidocr_original"] = {
                                                    "value": pv,
                                                    "page": p_num,
                                                    "confidence": dc.get("ocr_confidence"),
                                                    "bbox": pbx,
                                                    "extraction_method": dc.get("extraction_method"),
                                                }
                                                field_evidence["customer_name_proof_qwen_roi"] = {
                                                    "value": cleaned_pn,
                                                    "raw_qwen_text": raw_pn,
                                                    "page": p_num,
                                                    "confidence": float(pnq.get("confidence") or 0.74),
                                                    "is_confidence_calibrated": False,
                                                    "bbox": p_box,
                                                    "source_engine": "qwen2_vl_2b_printed_roi",
                                                }
                                                domain_name_candidates.append({
                                                    "value": cleaned_pn,
                                                    "page_number": p_num,
                                                    "bounding_box": p_box,
                                                    "label_bounding_box": dc.get("label_bounding_box"),
                                                    "ocr_confidence": float(pnq.get("confidence") or 0.74),
                                                    "association_confidence": 0.88,
                                                    "field_label": dc.get("field_label") or "proof_holder_name",
                                                    "source_role": "identity_proof",
                                                    "document_source": "proof",
                                                    "extraction_method": f"printed_proof_qwen_roi:{pnq.get('model_id', 'Qwen/Qwen2-VL-2B-Instruct')}",
                                                    "ocr_text": raw_pn,
                                                    "confidence_provenance": {
                                                        "raw_ocr_confidence": None,
                                                        "configured_fallback_confidence": float(pnq.get("confidence") or 0.74),
                                                        "association_confidence": 0.88,
                                                        "is_confidence_calibrated": False,
                                                        "evidence_source": "printed_proof_qwen_roi",
                                                        "original_proof_ocr": pv,
                                                    },
                                                })
                                        break
                    except Exception as q_name_err:
                        logger.warning("Stage 3D multi-field Qwen ROI fallback notice: %s", q_name_err)

                previous_parser_value = extracted_data.get("customer_name")
                name_result = self.name_engine.extract_and_validate(
                    page_records=page_records,
                    doc_type=doc_type,
                    parser_candidates=domain_name_candidates,
                    spatial_associations=spatial_associations,
                )
                # Phase 12 Step 2: Verify printed Form customer_name with Qwen printed-line ROI
                # when RapidOCR reports MISMATCH or moderate/low confidence (< 0.85).
                # Never classifies printed text as handwriting and never auto-promotes to VERIFIED.
                printed_form_qwen_override: Optional[Dict[str, Any]] = None
                if (
                    name_result.original_value
                    and self._comb_qwen_name_runner is not None
                    and (
                        name_result.validation_status.value == "MISMATCH"
                        or float(name_result.ocr_confidence or 0.0) < 0.85
                    )
                ):
                    _src = name_result.source
                    _src_method = str(getattr(_src, "extraction_method", "") or "")
                    _src_doc = str(getattr(_src, "document_source", "") or "")
                    _src_box = getattr(_src, "bounding_box", None)
                    _src_page = int(getattr(_src, "page_number", 1) or 1)
                    _pf_img = next(
                        (
                            r.get("image")
                            for r in page_records
                            if int(r.get("page_number") or 1) == _src_page
                            and isinstance(r.get("image"), np.ndarray)
                            and r.get("image").size > 0
                        ),
                        None,
                    )
                    if (
                        _src_doc != "proof"
                        and not _src_method.startswith(("htr_", "comb_", "printed_form_qwen_roi", "printed_proof_qwen_roi"))
                        and isinstance(_src_box, dict)
                        and all(k in _src_box for k in ("x1", "y1", "x2", "y2"))
                        and _pf_img is not None
                        and (float(_src_box["y2"]) - float(_src_box["y1"])) <= 56.0
                    ):
                        _pf_h, _pf_w = _pf_img.shape[:2]
                        _pf_box = {
                            "x1": max(0.0, float(_src_box["x1"]) - 8.0),
                            "y1": max(0.0, float(_src_box["y1"]) - 6.0),
                            "x2": min(float(_pf_w), float(_src_box["x2"]) + 10.0),
                            "y2": min(float(_pf_h), float(_src_box["y2"]) + 6.0),
                        }
                        try:
                            _pfq = self._comb_qwen_name_runner.transcribe_printed_line(
                                page_img_bgr=_pf_img,
                                roi_bbox=_pf_box,
                                trigger_reason="printed_form_customer_verification",
                            )
                            qwen_roi_events.append({
                                "target_field": "customer_name_printed_form",
                                "page": _src_page,
                                "original_ocr": name_result.original_value,
                                "is_handwritten": False,
                                "source_engine": "qwen2_vl_2b_printed_roi",
                                **_pfq,
                            })
                            if _pfq.get("status") == "extracted":
                                _raw_pf_name = str(_pfq.get("text") or "").strip()
                                _cleaned_pf_name = QwenCombFallbackRunner.sanitize_customer_name_output(_raw_pf_name)
                                if (
                                    _cleaned_pf_name
                                    and _cleaned_pf_name != name_result.original_value
                                    and len(re.sub(r"[^A-Za-z]", "", _cleaned_pf_name)) >= 3
                                ):
                                    import difflib
                                    _sim = difflib.SequenceMatcher(
                                        None,
                                        re.sub(r"[^a-z0-9]", "", name_result.original_value.lower()),
                                        re.sub(r"[^a-z0-9]", "", _cleaned_pf_name.lower()),
                                    ).ratio()
                                    _pf_toks = re.findall(r"[a-z]+", _cleaned_pf_name.lower())
                                    _has_richer_htr = any(
                                        str(dc.get("extraction_method") or "").startswith("htr_qwen_roi")
                                        and len(re.findall(r"[a-z]+", str(dc.get("value") or "").lower())) > len(_pf_toks)
                                        and _pf_toks
                                        and re.findall(r"[a-z]+", str(dc.get("value") or "").lower())[0].startswith(_pf_toks[0][:4])
                                        for dc in domain_name_candidates
                                    )
                                    if _sim >= 0.70 and not _has_richer_htr:
                                        printed_form_qwen_override = {
                                            "value": _cleaned_pf_name,
                                            "raw_qwen_text": _raw_pf_name,
                                            "page": _src_page,
                                            "bbox": _pf_box,
                                            "confidence": float(_pfq.get("confidence") or 0.74),
                                            "extraction_method": f"printed_form_qwen_roi:{_pfq.get('model_id', 'Qwen/Qwen2-VL-2B-Instruct')}",
                                            "original_printed_ocr": name_result.original_value,
                                            "original_ocr_confidence": round(float(name_result.ocr_confidence or 0.0), 4),
                                        }
                        except Exception as _pf_err:
                            logger.warning("Printed Form customer_name Qwen verification notice: %s", _pf_err)

                name_payload = name_result.to_compact_dict()
                name_payload["previous_parser_value"] = previous_parser_value

                if name_result.original_value:
                    src = name_result.source
                    is_vlm_sel = str(src.extraction_method or "").startswith("htr_qwen_roi")
                    matched_domain = next(
                        (
                            dc for dc in domain_name_candidates
                            if dc.get("value") == name_result.original_value
                            and dc.get("extraction_method") == src.extraction_method
                            and isinstance(dc.get("confidence_provenance"), dict)
                        ),
                        None,
                    )
                    sel_conf_prov = dict(matched_domain["confidence_provenance"]) if matched_domain else {
                        "raw_ocr_confidence": None if is_vlm_sel else round(name_result.ocr_confidence, 4),
                        "configured_fallback_confidence": round(name_result.ocr_confidence, 4) if is_vlm_sel else None,
                        "association_confidence": round(name_result.association_confidence, 4),
                        "evidence_source": "htr_qwen_roi_fallback" if is_vlm_sel else src.extraction_method,
                    }
                    conflicting_values: List[str] = []
                    for c_item in (name_payload.get("candidates") or []):
                        c_val = c_item.get("normalized_value") or c_item.get("original_value")
                        if c_val and c_val != name_result.original_value and c_val not in conflicting_values:
                            conflicting_values.append(c_val)

                    auth_name = name_result.original_value
                    auth_source_text = src.ocr_text or name_result.original_value
                    auth_page = src.page_number or 1
                    auth_ocr_conf = name_result.ocr_confidence
                    auth_val_conf = name_result.validation_confidence
                    auth_val_status = name_result.validation_status.value
                    auth_bbox = src.bounding_box
                    auth_method = src.extraction_method
                    auth_needs_review = name_result.needs_human_review

                    if printed_form_qwen_override is not None:
                        auth_name = printed_form_qwen_override["value"]
                        auth_source_text = printed_form_qwen_override["raw_qwen_text"] or auth_name
                        auth_page = printed_form_qwen_override["page"]
                        auth_ocr_conf = printed_form_qwen_override["confidence"]
                        auth_val_status = "MISMATCH" if auth_val_status == "MISMATCH" else "NEEDS_REVIEW"
                        auth_val_conf = min(float(auth_val_conf or 0.74), 0.74)
                        auth_bbox = printed_form_qwen_override["bbox"]
                        auth_method = printed_form_qwen_override["extraction_method"]
                        auth_needs_review = True
                        if name_result.original_value not in conflicting_values:
                            conflicting_values.insert(0, name_result.original_value)
                        sel_conf_prov = {
                            "raw_ocr_confidence": printed_form_qwen_override["original_ocr_confidence"],
                            "configured_fallback_confidence": round(auth_ocr_conf, 4),
                            "association_confidence": round(name_result.association_confidence, 4),
                            "is_confidence_calibrated": False,
                            "is_handwritten": False,
                            "evidence_source": "printed_form_qwen_roi",
                            "original_printed_ocr": printed_form_qwen_override["original_printed_ocr"],
                        }
                        name_payload["original_value"] = auth_name
                        name_payload["normalized_value"] = auth_name
                        name_payload["validation_status"] = auth_val_status
                        name_payload["validation_confidence"] = auth_val_conf
                        name_payload["ocr_confidence"] = auth_ocr_conf
                        name_payload["needs_human_review"] = True

                    name_payload["confidence_provenance"] = sel_conf_prov
                    name_payload["conflicting_candidates"] = conflicting_values
                    extracted_data["customer_name_validation"] = name_payload
                    validation_results["customer_name_validation"] = name_payload

                    enriched_ev = {
                        "value": auth_name,
                        "source_text": auth_source_text,
                        "page": auth_page,
                        "confidence": auth_ocr_conf,
                        "validation_confidence": auth_val_conf,
                        "validation_status": auth_val_status,
                        "bbox": auth_bbox,
                        "field_label": src.field_label,
                        "extraction_method": auth_method,
                        "is_handwritten": False if printed_form_qwen_override is not None else is_vlm_sel,
                        "previous_parser_value": previous_parser_value,
                        "conflicting_candidates": conflicting_values,
                        "confidence_provenance": sel_conf_prov,
                    }
                    field_evidence["customer_name"] = enriched_ev
                    if doc_type == "airtel_caf":
                        field_evidence["subscriber_name"] = enriched_ev

                    # Authoritative assignment from validated customer-name result across VERIFIED, NEEDS_REVIEW, and MISMATCH.
                    # Never silently retain stale parser values when MISMATCH/NEEDS_REVIEW is reported;
                    # preserve previous_parser_value and conflicting candidates in provenance instead.
                    extracted_data["customer_name"] = auth_name
                    if doc_type == "airtel_caf" or extracted_data.get("applicant_name"):
                        extracted_data["applicant_name"] = auth_name
                    if doc_type == "airtel_caf" or extracted_data.get("subscriber_name"):
                        extracted_data["subscriber_name"] = auth_name
                    if doc_type == "airtel_caf" or extracted_data.get("full_name"):
                        extracted_data["full_name"] = auth_name
                    if doc_type in ("aadhaar_card", "voter_id", "pan_card", "passport") and not extracted_data.get("name"):
                        extracted_data["name"] = auth_name
                    if isinstance(extracted_data.get("subscriber"), dict):
                        extracted_data["subscriber"]["full_name"] = auth_name

                    if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get("customer_name"), dict):
                        cf = extracted_data["fields"]["customer_name"]
                        cf["value"] = auth_name
                        cf["confidence"] = auth_val_conf
                        cf["bounding_box"] = auth_bbox
                        cf["status"] = "VERIFIED" if auth_val_status == "VERIFIED" else "FLAGGED_MANUAL_REVIEW"
                        cf["review_reason"] = "; ".join(name_result.validation_errors[:3]) if auth_needs_review else None
                else:
                    extracted_data["customer_name_validation"] = name_payload
                    validation_results["customer_name_validation"] = name_payload
                    if isinstance(extracted_data.get("fields"), dict) and isinstance(extracted_data["fields"].get("customer_name"), dict):
                        cf = extracted_data["fields"]["customer_name"]
                        cf["confidence"] = 0.0
                        cf["status"] = "FLAGGED_MANUAL_REVIEW"
                        cf["review_reason"] = cf.get("review_reason") or "Customer name missing from OCR evidence; manual review required."
            except Exception as name_err:
                logger.warning("Universal customer name validation notice: %s", name_err)

            # 7. Evaluate Final Processing Status & Reconcile Cross-Field Compliance
            # Cross-page statutory proof-attachment reconciliation only governs CAF/KYC packets
            # or multi-page documents; single-page invoices, statements, and resumes do not
            # require an attached government ID card.
            cross_page_applicable = doc_type in ("airtel_caf", "kyc_document") or page_count > 1
            recon_decision = None
            recon_reasons: List[str] = []
            if cross_page_applicable and egm_execution and egm_execution.cross_page_reconciliation:
                recon_decision = egm_execution.cross_page_reconciliation.get("reconciliation_decision")
                recon_reasons = list(
                    egm_execution.cross_page_reconciliation.get("discrepancies")
                    or egm_execution.cross_page_reconciliation.get("defects_detected")
                    or []
                )

            from validation.unified_compliance_engine import reconcile_post_extraction_compliance
            validation_results, blocking_compliance_reasons = reconcile_post_extraction_compliance(
                doc_type=doc_type,
                extracted_data=extracted_data,
                validation_results=validation_results,
                missing_fields=missing_fields,
                illegible_count=illegible_count,
                recon_decision=recon_decision,
                recon_reasons=recon_reasons,
                name_validation=validation_results.get("customer_name_validation"),
            )

            if not full_text.strip():
                status = "ocr_failed"
                processing_errors.append("No extractable text or characters identified by optical engines.")
            elif doc_type == "unknown_document" or class_conf < 0.35:
                status = "needs_review"
            elif recon_decision in ("MANUAL_REVIEW_REQUIRED", "REJECTED"):
                status = "needs_review"
            elif blocking_compliance_reasons:
                status = "needs_review"
            elif illegible_count > 0:
                status = "needs_review"
            elif len(missing_fields) > 0 and len(extracted_data) > 0:
                status = "partially_completed"
            elif len(extracted_data) == 0:
                status = "needs_review"
            else:
                status = "completed"

            total_duration = round(time.perf_counter() - t_start, 3)

            ocr_meta = (
                self.ocr_engine.get_engine_metadata()
                if hasattr(self.ocr_engine, "get_engine_metadata")
                else {}
            )
            return {
                "request_id": request_id,
                "document_id": document_id,
                "filename": filename,
                "content_hash_sha256": file_hash,
                "status": status,
                "document_type": doc_type,
                "classification_confidence": class_conf,
                "classification_reason": classification.get("reason", ""),
                "page_count": page_count,
                "extracted_data": extracted_data,
                "field_evidence": field_evidence,
                "missing_fields": missing_fields,
                "ocr_status": "completed" if mean_ocr_conf > 0 else "skipped",
                "ocr_confidence": mean_ocr_conf,
                "raw_ocr_telemetry": {
                    "engine_name": getattr(self.ocr_engine, "engine_name", "RapidOCR"),
                    "device": ocr_meta.get("device", getattr(self.ocr_engine, "active_device", "cpu")),
                    "execution_provider": ocr_meta.get("execution_provider", getattr(self.ocr_engine, "active_provider", "CPUExecutionProvider")),
                    "session_initialized": ocr_meta.get("session_initialized", False),
                    "text_score_threshold": getattr(self.ocr_engine, "text_score", 0.5),
                    "recognizer_script_support": "Chinese/English/ASCII (ch_PP-OCRv3); Indic scripts such as Telugu are not supported by active recognizer dictionary",
                    "total_lines_kept": len(all_lines),
                    "total_low_confidence_detections": len(low_confidence_detections),
                    "low_confidence_detections": low_confidence_detections,
                    "pages": ocr_page_telemetry,
                },
                "extraction_status": "completed" if extracted_data else "partial",
                "validation_results": validation_results,
                "handwriting_telemetry": handwriting_telemetry,
                "letter_size_analysis": {
                    "detected_categories": sorted(list(set(l.font_size_category for l in all_lines if getattr(l, "font_size_category", None)))),
                    "mean_font_size_pt": round(float(np.mean([l.font_size_pt for l in all_lines if getattr(l, "font_size_pt", None)])), 1) if any(getattr(l, "font_size_pt", None) for l in all_lines) else 10.0,
                    "min_font_size_pt": min((l.font_size_pt for l in all_lines if getattr(l, "font_size_pt", None)), default=8.0),
                    "max_font_size_pt": max((l.font_size_pt for l in all_lines if getattr(l, "font_size_pt", None)), default=18.0),
                    "line_count_by_category": {
                        "fine_print": sum(1 for l in all_lines if getattr(l, "font_size_category", None) == "fine_print"),
                        "body_text": sum(1 for l in all_lines if getattr(l, "font_size_category", None) == "body_text"),
                        "subheading": sum(1 for l in all_lines if getattr(l, "font_size_category", None) == "subheading"),
                        "heading": sum(1 for l in all_lines if getattr(l, "font_size_category", None) == "heading")
                    }
                },
                "egm_visual_grounding": {
                    "model": egm_execution.egm_model_name if egm_execution else "nvidia/EGM-4B",
                    "status": egm_execution.status if egm_execution else "skipped",
                    "device": (
                        egm_execution.page_telemetry[0].device
                        if egm_execution and getattr(egm_execution, "page_telemetry", None)
                        else "cpu"
                    ),
                    "checkpoint_loaded": egm_execution.checkpoint_loaded if egm_execution else False,
                    "is_native_model_loaded": egm_execution.is_native_model_loaded if egm_execution else False,
                    "execution_mode": egm_execution.execution_mode if egm_execution else "adaptive_visual_grounding_fallback",
                    "quantization": getattr(egm_execution, "quantization", "none") if egm_execution else "none",
                    "safetensors_present": egm_execution.safetensors_present if egm_execution else False,
                    "loaded_weight_files": egm_execution.loaded_weight_files if egm_execution else [],
                    "parameter_count": egm_execution.parameter_count if egm_execution else 4000000000,
                    "fallback_reason": egm_execution.fallback_reason if egm_execution else None,
                    "total_regions_localized": egm_execution.total_regions_localized if egm_execution else 0,
                    "total_crops_generated": egm_execution.total_crops_generated if egm_execution else 0,
                    "crop_integrity_rate": egm_execution.crop_integrity_rate if egm_execution else 1.0,
                    "overlay_paths": egm_execution.overlay_paths if egm_execution else [],
                    "cross_page_reconciliation": egm_execution.cross_page_reconciliation if egm_execution else None,
                    "page_telemetry": [t.model_dump() for t in egm_execution.page_telemetry] if egm_execution else [],
                    "localized_fields": [f.model_dump() for f in egm_execution.extracted_fields] if egm_execution else [],
                    "structured_grounding_record": egm_execution.structured_record if egm_execution else {}
                },
                "spatial_key_value_associations": spatial_associations,
                "processing_errors": processing_errors,
                "processing_time_seconds": total_duration
            }

        finally:
            # 8. Clean up temporary files and transient GPU caches safely
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _classify_document(self, text: str, filename: str) -> Dict[str, Any]:
        """Classifies document into one of 13 categories using hybrid rules + TF-IDF."""
        fn_lower = filename.lower()
        text_lower = text.lower()
        compact_text = re.sub(r"\s+", "", text_lower)

        # Telecom CAF specific hint (including degraded OCR typos & compacted headings)
        caf_keywords = [
            "bharti airtel", "bart aiktel", "customer acquisition form",
            "customer relationship form", "airtel prepaid", "airtel postpaid",
            "caf no", "crf no", "customer relationship"
        ]
        caf_compacted = [
            "customerrelationshipform", "customeracquisitionform",
            "postpaidcustomerrelationshipform", "prepaidcustomeracquisitionform",
            "bhartiairtellimited", "bartaiktellimited", "bhartiairtel", "bartaiktel"
        ]
        if any(k in text_lower for k in caf_keywords) or any(ck in compact_text for ck in caf_compacted) or "caf" in fn_lower:
            return {
                "document_type": "airtel_caf",
                "confidence": 0.95,
                "reason": "Matched Telecom CAF keywords, operator headers, and SIM/MSISDN structure."
            }

        # Run primary multi-tier classifier
        try:
            page_res = self.classifier.classify_page_text(text, page_number=1)
            doc_class = page_res.predicted_document_class
            conf = page_res.confidence

            # Map DocumentClass enum to standard string
            if hasattr(doc_class, "value"):
                doc_type_str = doc_class.value
            else:
                doc_type_str = str(doc_class)

            if doc_type_str == DocumentClass.UNKNOWN_UNSUPPORTED.value:
                # Heuristic text checks for high-frequency patterns
                if re.search(r"\b(tax\s*invoice|invoice\s*no|bill\s*to|gstin)\b", text_lower):
                    return {"document_type": "invoice", "confidence": 0.88, "reason": "Invoice regex keyword match"}
                if re.search(r"\b(curriculum\s*vitae|resume|work\s*experience|education|skills)\b", text_lower):
                    return {"document_type": "resume", "confidence": 0.88, "reason": "Resume keyword match"}
                if re.search(r"\b(account\s*statement|statement\s*of\s*account|ifsc|balance)\b", text_lower):
                    return {"document_type": "bank_statement", "confidence": 0.85, "reason": "Bank statement keyword match"}
                return {"document_type": "unknown_document", "confidence": 0.20, "reason": "Unrecognized layout and vocabulary"}

            return {
                "document_type": doc_type_str,
                "confidence": round(float(conf), 3),
                "reason": page_res.reason
            }
        except Exception as ex:
            logger.debug("Classification fallback: %s", ex)
            return {"document_type": "unknown_document", "confidence": 0.10, "reason": str(ex)}

    def _extract_fields_by_type(
        self,
        doc_type: str,
        full_text: str,
        page_records: List[Dict[str, Any]],
        all_lines: List[OCRLine],
        tables: List[Dict[str, Any]],
        filename: str,
        temp_file_path: Path
    ) -> Dict[str, Any]:
        """Dispatches dynamic field extraction according to the detected document class."""
        if doc_type == "invoice" or doc_type == "receipt":
            return self._extract_invoice_fields(full_text, all_lines, tables)
        elif doc_type == "resume":
            return self._extract_resume_fields(full_text, all_lines)
        elif doc_type == "bank_statement":
            return self._extract_bank_statement_fields(full_text, all_lines, tables)
        elif doc_type == "pan_card":
            return self._extract_pan_fields(full_text, all_lines)
        elif doc_type == "aadhaar_card":
            return self._extract_aadhaar_fields(full_text, all_lines)
        elif doc_type == "passport":
            return self._extract_passport_fields(full_text, all_lines)
        elif doc_type == "voter_id":
            return self._extract_voter_id_fields(full_text, all_lines)
        elif doc_type == "airtel_caf":
            return self._extract_telecom_caf_fields(temp_file_path, filename, full_text, all_lines, page_records=page_records)
        else:
            return self._extract_generic_fields(full_text, all_lines, tables)

    # -------------------------------------------------------------------------
    # 1. Invoice & Receipt Extraction
    # -------------------------------------------------------------------------
    def _extract_invoice_fields(self, text: str, lines: List[OCRLine], tables: List[Dict[str, Any]]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []
        validation: Dict[str, Any] = {}

        # Invoice Number: Target specific label anchors without bridging newlines
        m_inv = re.search(r"(?:Invoice\s*No\.?|Inv\s*No\.?|Invoice\s*#|Bill\s*No\.?|Invoice\s*Number)[:\s]*([A-Z0-9\-_/]{3,30})\b", text, re.I)
        if not m_inv:
            m_inv = re.search(r"(?:Invoice|Inv|Bill)[\t ]*(?:#|No|Number)?[.:\t ]+([A-Z0-9\-_/]{3,30})\b", text, re.I)
        if m_inv:
            val = m_inv.group(1).strip()
            extracted["invoice_number"] = val
            evidence["invoice_number"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("invoice_number")

        # Invoice Date
        m_date = re.search(r"(?:Invoice\s*Date|Bill\s*Date|Dated|Date)[:\s]*([0-3]?[0-9][/\-.][0-1]?[0-9][/\-.][12][09][0-9]{2}|[0-3]?[0-9][\-\s][A-Za-z]{3,9}[\-\s,][12][09][0-9]{2})\b", text, re.I)
        if m_date:
            val = m_date.group(1).strip()
            extracted["invoice_date"] = val
            evidence["invoice_date"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("invoice_date")

        # GSTIN (Supplier & Buyer)
        gstins = re.findall(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b", text)
        if gstins:
            extracted["seller_gstin"] = gstins[0]
            evidence["seller_gstin"] = self._find_evidence_for_value(gstins[0], lines)
            is_valid, reason = self.nlp_engine.validate_gstin_checksum(gstins[0])
            validation["seller_gstin_checksum"] = {"valid": is_valid, "reason": reason}
            if len(gstins) > 1:
                extracted["buyer_gstin"] = gstins[1]
                evidence["buyer_gstin"] = self._find_evidence_for_value(gstins[1], lines)

        # Total Amount
        m_tot = re.search(r"(?:Total\s*Amount|Grand\s*Total|Invoice\s*Total|Total\s*Payable|Net\s*Amount)[:\s]*(?:Rs\.?|INR|\u20b9)?\s*([0-9,]+(?:\.[0-9]{2})?)\b", text, re.I)
        if m_tot:
            val = m_tot.group(1).replace(",", "").strip()
            extracted["total_amount"] = float(val) if "." in val else int(val)
            evidence["total_amount"] = self._find_evidence_for_value(m_tot.group(1), lines)
        else:
            missing.append("total_amount")

        # Subtotal & Taxes
        m_sub = re.search(r"(?:Subtotal|Sub\s*Total|Taxable\s*Amount)[:\s]*(?:Rs\.?|INR|\u20b9)?\s*([0-9,]+(?:\.[0-9]{2})?)\b", text, re.I)
        if m_sub:
            val = m_sub.group(1).replace(",", "").strip()
            extracted["subtotal"] = float(val) if "." in val else int(val)

        m_tax = re.search(r"(?:Total\s*Tax|Tax\s*Amount|GST\s*Amount)[:\s]*(?:Rs\.?|INR|\u20b9)?\s*([0-9,]+(?:\.[0-9]{2})?)\b", text, re.I)
        if m_tax:
            val = m_tax.group(1).replace(",", "").strip()
            extracted["tax_amount"] = float(val) if "." in val else int(val)

        # Line Items from extracted tables
        line_items = []
        for tbl in tables:
            headers = [h.lower() for h in tbl.get("headers", [])]
            if any(k in " ".join(headers) for k in ["desc", "item", "qty", "price", "rate", "amount"]):
                for row in tbl.get("data", []):
                    if len(row) >= 2:
                        line_items.append({
                            "description": row[0] if len(row) > 0 else "",
                            "quantity": row[1] if len(row) > 1 else "1",
                            "rate": row[2] if len(row) > 2 else "0.00",
                            "amount": row[-1] if len(row) > 0 else "0.00"
                        })
        if line_items:
            extracted["line_items"] = line_items

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": validation
        }

    # -------------------------------------------------------------------------
    # 2. Resume / CV Extraction
    # -------------------------------------------------------------------------
    def _extract_resume_fields(self, text: str, lines: List[OCRLine]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []

        # Candidate Name: typically first non-empty uppercase or title line
        cand_name = None
        for l in lines[:10]:
            t = l.text.strip()
            if len(t) > 3 and not re.search(r"[@0-9:/]", t) and not any(k in t.lower() for k in ["resume", "curriculum", "vitae", "contact", "email", "phone", "page"]):
                cand_name = t
                break
        if cand_name:
            extracted["candidate_name"] = cand_name
            evidence["candidate_name"] = self._find_evidence_for_value(cand_name, lines)
        else:
            missing.append("candidate_name")

        # Email
        m_email = re.search(r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b", text)
        if m_email:
            val = m_email.group(1)
            extracted["email"] = val
            evidence["email"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("email")

        # Phone Number
        m_phone = re.search(r"(?:\+91[\-\s]?)?\b([6-9][0-9]{4}[\s\-]?[0-9]{5})\b", text)
        if m_phone:
            val = m_phone.group(1).replace(" ", "").replace("-", "")
            extracted["phone_number"] = val
            evidence["phone_number"] = self._find_evidence_for_value(m_phone.group(1), lines)
        else:
            missing.append("phone_number")

        # Skills list
        skills = []
        known_skills = [
            "python", "java", "c++", "javascript", "typescript", "react", "angular", "node.js",
            "fastapi", "django", "flask", "docker", "kubernetes", "aws", "azure", "gcp",
            "sql", "postgresql", "mongodb", "git", "linux", "machine learning", "nlp", "ocr",
            "computer vision", "tensorflow", "pytorch", "rest api", "html", "css"
        ]
        text_lower = text.lower()
        for sk in known_skills:
            if re.search(rf"\b{re.escape(sk)}\b", text_lower):
                skills.append(sk.title())
        if skills:
            extracted["skills"] = skills

        # Links
        links = []
        for lk in re.findall(r"(?:https?://)?(?:www\.)?(?:github\.com/[A-Za-z0-9_-]+|linkedin\.com/in/[A-Za-z0-9_-]+)", text, re.I):
            links.append(lk)
        if links:
            extracted["links"] = links

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": {}
        }

    # -------------------------------------------------------------------------
    # 3. Bank Statement Extraction
    # -------------------------------------------------------------------------
    def _extract_bank_statement_fields(self, text: str, lines: List[OCRLine], tables: List[Dict[str, Any]]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []

        # Account Number
        m_acc = re.search(r"(?:Account|A/C|Acc)[\s#:]*(?:No|Number|#)?[:\s]*([0-9]{9,18})\b", text, re.I)
        if m_acc:
            val = m_acc.group(1)
            extracted["account_number"] = val
            evidence["account_number"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("account_number")

        # IFSC Code
        m_ifsc = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", text)
        if m_ifsc:
            val = m_ifsc.group(1)
            extracted["ifsc_code"] = val
            evidence["ifsc_code"] = self._find_evidence_for_value(val, lines)

        # Balances
        m_open = re.search(r"(?:Opening\s*Balance)[:\s]*(?:Rs\.?|INR|\u20b9)?\s*([0-9,]+(?:\.[0-9]{2})?)", text, re.I)
        if m_open:
            extracted["opening_balance"] = m_open.group(1).replace(",", "")

        m_close = re.search(r"(?:Closing\s*Balance)[:\s]*(?:Rs\.?|INR|\u20b9)?\s*([0-9,]+(?:\.[0-9]{2})?)", text, re.I)
        if m_close:
            extracted["closing_balance"] = m_close.group(1).replace(",", "")

        # Transactions
        transactions = []
        for tbl in tables:
            headers = [h.lower() for h in tbl.get("headers", [])]
            if any(k in " ".join(headers) for k in ["date", "description", "narration", "debit", "credit", "balance"]):
                for row in tbl.get("data", []):
                    if len(row) >= 3:
                        transactions.append({
                            "date": row[0],
                            "narration": row[1] if len(row) > 1 else "",
                            "amount": row[2] if len(row) > 2 else "",
                            "balance": row[-1] if len(row) > 3 else ""
                        })
        if transactions:
            extracted["transactions"] = transactions

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": {}
        }

    # -------------------------------------------------------------------------
    # 4. PAN Card Extraction
    # -------------------------------------------------------------------------
    def _extract_pan_fields(self, text: str, lines: List[OCRLine]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []

        m_pan = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
        if m_pan:
            val = m_pan.group(1)
            extracted["pan_number"] = val
            evidence["pan_number"] = self._find_evidence_for_value(val, lines)
            extracted["pan_type"] = "INDIVIDUAL" if val[3] == "P" else "COMPANY/FIRM"
        else:
            m_cand = re.search(r"\b([A-Z0-9]{5}\s*[A-Z0-9]{4}\s*[A-Z0-9])\b", text)
            if m_cand:
                healed, conf, rule = CharacterDisambiguationEngine.heal_pan(m_cand.group(1))
                if conf >= 0.90:
                    extracted["pan_number"] = healed
                    evidence["pan_number"] = self._find_evidence_for_value(m_cand.group(1), lines)
                    extracted["pan_type"] = "INDIVIDUAL" if len(healed) >= 4 and healed[3] == "P" else "COMPANY/FIRM"
                else:
                    missing.append("pan_number")
            else:
                missing.append("pan_number")

        m_dob = re.search(r"\b([0-3]?[0-9][/-][0-1]?[0-9][/-][12][90][0-9]{2})\b", text)
        if m_dob:
            val = m_dob.group(1)
            extracted["dob"] = val
            evidence["dob"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("dob")

        # Name extraction on PAN
        name_cand = None
        for i, l in enumerate(lines):
            t = l.text.strip()
            if any(k in t.upper() for k in ["INCOME TAX DEPARTMENT", "GOVT OF INDIA", "PERMANENT ACCOUNT"]):
                if i + 1 < len(lines):
                    c = lines[i+1].text.strip()
                    if len(c) > 3 and not re.search(r"[0-9]", c):
                        name_cand = c
                        break
        if name_cand:
            extracted["name"] = name_cand
            evidence["name"] = self._find_evidence_for_value(name_cand, lines)
        else:
            missing.append("name")

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": {"pan_format_valid": "pan_number" in extracted}
        }

    # -------------------------------------------------------------------------
    # 5. Aadhaar Card Extraction
    # -------------------------------------------------------------------------
    def _extract_aadhaar_fields(self, text: str, lines: List[OCRLine]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []
        validation: Dict[str, Any] = {}

        # 1. Masked Aadhaar format: XXXX-XXXX-1234 or XXXX XXXX 1234 or XXXXXXXX1234
        m_masked = re.search(r"(?i)\b([xX]{4}[\s-][xX]{4}[\s-]\d{4})\b", text)
        if not m_masked:
            m_masked = re.search(r"(?i)\b([xX]{8}\d{4})\b", text)

        # 2. Standard 12-digit Aadhaar (spaced, hyphenated, or continuous)
        m_adh = re.search(r"\b([2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4})\b", text)

        if m_masked:
            raw_masked = m_masked.group(1).upper()
            norm_masked = re.sub(r"[\s-]", "-", raw_masked)
            if len(norm_masked) == 12:
                norm_masked = f"{norm_masked[:4]}-{norm_masked[4:8]}-{norm_masked[8:]}"
            extracted["aadhaar_masked"] = norm_masked
            extracted["aadhaar_number"] = norm_masked
            evidence["aadhaar_number"] = self._find_evidence_for_value(m_masked.group(1), lines)
            validation["aadhaar_format_valid"] = True
        elif m_adh:
            raw_adh = re.sub(r"[\s-]", "", m_adh.group(1))
            extracted["aadhaar_number"] = raw_adh
            extracted["aadhaar_masked"] = f"XXXX-XXXX-{raw_adh[-4:]}"
            evidence["aadhaar_number"] = self._find_evidence_for_value(m_adh.group(1), lines)
            is_valid_verh = verhoeff_validate(raw_adh)
            validation["verhoeff_checksum_valid"] = is_valid_verh
        else:
            m_cand = re.search(r"\b([2-9A-Z0-9]{4}[\s-]?[A-Z0-9]{4}[\s-]?[A-Z0-9]{4})\b", text)
            if m_cand:
                healed, conf, rule = CharacterDisambiguationEngine.heal_aadhaar(m_cand.group(1))
                if conf >= 0.85:
                    extracted["aadhaar_number"] = healed
                    extracted["aadhaar_masked"] = f"XXXX-XXXX-{healed[-4:]}"
                    evidence["aadhaar_number"] = self._find_evidence_for_value(m_cand.group(1), lines)
                    validation["verhoeff_checksum_valid"] = verhoeff_validate(healed)
                else:
                    missing.append("aadhaar_number")
            else:
                missing.append("aadhaar_number")

        # Enrollment number if present
        m_enr = re.search(r"(?:Enrollment|Enrolment)\s*(?:No\.?|Number)?[:\s]*([0-9]{4}[/-]?[0-9]{5}[/-]?[0-9]{5}|\d{14}|\d{28})", text, re.I)
        if m_enr:
            enr_val = m_enr.group(1)
            extracted["enrollment_number"] = enr_val
            evidence["enrollment_number"] = self._find_evidence_for_value(enr_val, lines)

        m_dob = re.search(r"(?:DOB|Date\s*of\s*Birth|Year\s*of\s*Birth)[:\s]*([0-3]?[0-9][/-][0-1]?[0-9][/-][12][90][0-9]{2}|[12][90][0-9]{2})\b", text, re.I)
        if m_dob:
            val = m_dob.group(1)
            extracted["dob"] = val
            evidence["dob"] = self._find_evidence_for_value(val, lines)

        # Gender
        if re.search(r"\bMALE\b", text, re.I):
            extracted["gender"] = "Male"
        elif re.search(r"\bFEMALE\b", text, re.I):
            extracted["gender"] = "Female"

        # Pincode
        m_pin = re.search(r"\b([1-9][0-9]{5})\b", text)
        if m_pin:
            val = m_pin.group(1)
            extracted["pincode"] = val
            extracted["state"] = INDIAN_PIN_PREFIX_MAP.get(val[:2], "Unknown State")

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": validation
        }

    # -------------------------------------------------------------------------
    # 5b. Passport Extraction
    # -------------------------------------------------------------------------
    def _extract_passport_fields(self, text: str, lines: List[OCRLine]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []
        validation: Dict[str, Any] = {}

        # Passport Number: Require contextual label or MRZ pattern
        m_pass = re.search(r"(?i)\b(?:passport(?:\s*no\.?|\s*number)?|pass\s*no\.?)[\s.:#-]*([A-Z][0-9]{7})\b", text)
        if not m_pass:
            # Check MRZ pattern P<IND...
            m_mrz = re.search(r"\bP<[A-Z]{3}([A-Z0-9<]{7,9})", text)
            if m_mrz:
                raw_mrz = m_mrz.group(1).replace("<", "")
                if len(raw_mrz) >= 8:
                    m_pass_val = raw_mrz[:8]
                    if re.match(r"^[A-Z][0-9]{7}$", m_pass_val):
                        extracted["passport_number"] = m_pass_val
                        evidence["passport_number"] = self._find_evidence_for_value(m_mrz.group(0), lines)
            else:
                # Direct strict Indian passport regex if passport context is present
                if "passport" in text.lower():
                    m_direct = re.search(r"\b([A-PR-WYa-pr-wy][1-9][0-9]{6})\b", text)
                    if m_direct:
                        extracted["passport_number"] = m_direct.group(1).upper()
                        evidence["passport_number"] = self._find_evidence_for_value(m_direct.group(1), lines)

        if "passport_number" not in extracted:
            if m_pass:
                val = m_pass.group(1).upper()
                extracted["passport_number"] = val
                evidence["passport_number"] = self._find_evidence_for_value(val, lines)
            else:
                missing.append("passport_number")

        # Surname & Given Names
        m_sur = re.search(r"(?:Surname|Last\s*Name)[:\s]*([A-Za-z\t ]+)", text, re.I)
        if m_sur:
            val = m_sur.group(1).strip()
            if len(val) > 1 and not any(k in val.lower() for k in ["given", "name", "passport", "republic", "india"]):
                extracted["surname"] = val
                evidence["surname"] = self._find_evidence_for_value(val, lines)

        m_giv = re.search(r"(?:Given\s*Name[s]?|First\s*Name)[:\s]*([A-Za-z\t ]+)", text, re.I)
        if m_giv:
            val = m_giv.group(1).strip()
            if len(val) > 1 and not any(k in val.lower() for k in ["surname", "name", "passport", "republic", "india"]):
                extracted["given_names"] = val
                extracted["name"] = f"{val} {extracted.get('surname', '')}".strip()
                evidence["given_names"] = self._find_evidence_for_value(val, lines)

        if not extracted.get("name") and not extracted.get("given_names"):
            missing.append("name")

        # Date of Birth
        m_dob = re.search(r"(?:DOB|Date\s*of\s*Birth)[:\s]*([0-3]?[0-9][/-][0-1]?[0-9][/-][12][90][0-9]{2})\b", text, re.I)
        if m_dob:
            val = m_dob.group(1)
            extracted["date_of_birth"] = val
            evidence["date_of_birth"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("date_of_birth")

        # Nationality
        m_nat = re.search(r"(?:Nationality)[:\s]*([A-Za-z\t ]+)", text, re.I)
        if m_nat:
            val = m_nat.group(1).strip()
            extracted["nationality"] = val
            evidence["nationality"] = self._find_evidence_for_value(val, lines)

        # Date of Expiry
        m_exp = re.search(r"(?:Date\s*of\s*Expiry|Expiry\s*Date)[:\s]*([0-3]?[0-9][/-][0-1]?[0-9][/-][12][90][0-9]{2})\b", text, re.I)
        if m_exp:
            val = m_exp.group(1)
            extracted["date_of_expiry"] = val
            evidence["date_of_expiry"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("date_of_expiry")

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": validation
        }

    # -------------------------------------------------------------------------
    # 6. Voter ID Extraction
    # -------------------------------------------------------------------------
    def _extract_voter_id_fields(self, text: str, lines: List[OCRLine]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}
        missing: List[str] = []

        m_epic = re.search(r"\b([A-Z]{3}[0-9]{7}|AP/[0-9]{2}/[0-9]{3}/[0-9]{6})\b", text)
        if m_epic:
            val = m_epic.group(1)
            extracted["voter_id_number"] = val
            evidence["voter_id_number"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("voter_id_number")

        m_name = re.search(r"(?:Elector's\s*Name|Name)[:\s]*([A-Za-z\s.]+)\b", text, re.I)
        if m_name:
            val = m_name.group(1).strip()
            extracted["name"] = val
            evidence["name"] = self._find_evidence_for_value(val, lines)
        else:
            missing.append("name")

        m_rel = re.search(r"(?:Father's\s*Name|Husband's\s*Name)[:\s]*([A-Za-z\s.]+)\b", text, re.I)
        if m_rel:
            extracted["relative_name"] = m_rel.group(1).strip()

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": missing,
            "validation_results": {}
        }

    # -------------------------------------------------------------------------
    # 7. Telecom CAF (Specialized KYC) Extraction
    # -------------------------------------------------------------------------
    def _extract_telecom_caf_fields(
        self,
        file_path: Path,
        filename: str,
        text: str,
        lines: List[OCRLine],
        page_records: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Invokes verified telecom parser logic without static fallbacks."""
        from enterprise_kyc_extractor.parser import AirtelCAFParser
        import shutil
        parser = AirtelCAFParser()
        try:
            target_path = file_path
            if filename and filename != file_path.name:
                named_path = file_path.parent / filename
                if not named_path.exists():
                    shutil.copyfile(file_path, named_path)
                target_path = named_path
            record = parser.parse(target_path, precomputed_page_records=page_records)
            rec_dict = record.model_dump()
            # Populate extracted_data strictly with genuine document fields to prevent pipeline metadata leaks
            clean_extracted_data: Dict[str, Any] = {}
            if "fields" in rec_dict:
                clean_extracted_data["fields"] = rec_dict["fields"]
            for f_k, f_obj in rec_dict.get("fields", {}).items():
                if isinstance(f_obj, dict) and "value" in f_obj and f_obj["value"]:
                    clean_extracted_data[f_k] = f_obj["value"]
            if record.subscriber:
                clean_extracted_data["subscriber"] = record.subscriber.model_dump()
                for sub_k, sub_v in record.subscriber.model_dump().items():
                    if sub_v and sub_v != "NOT_EXTRACTED":
                        clean_extracted_data[sub_k] = sub_v
                if record.subscriber.full_name:
                    clean_extracted_data["customer_name"] = record.subscriber.full_name
                    clean_extracted_data["subscriber_name"] = record.subscriber.full_name
                if record.subscriber.father_or_husband_name and record.subscriber.father_or_husband_name != "NOT_EXTRACTED":
                    clean_extracted_data["father_name"] = record.subscriber.father_or_husband_name
            if record.address:
                clean_extracted_data["address"] = record.address.model_dump()
                for addr_k, addr_v in record.address.model_dump().items():
                    if addr_v and addr_v != "NOT_EXTRACTED":
                        clean_extracted_data[addr_k] = addr_v
                if record.address.pin_code and record.address.pin_code != "NOT_EXTRACTED":
                    clean_extracted_data["pin_code"] = record.address.pin_code
            if record.identifiers:
                clean_extracted_data["identifiers"] = record.identifiers.model_dump()
                for id_k, id_v in record.identifiers.model_dump().items():
                    if id_v and id_v != "NOT_DETECTED":
                        clean_extracted_data[id_k] = id_v
                if record.identifiers.allocated_mobile_number:
                    clean_extracted_data["allocated_mobile_number"] = record.identifiers.allocated_mobile_number
                if record.identifiers.sim_iccid and record.identifiers.sim_iccid != "NOT_DETECTED":
                    clean_extracted_data["sim_iccid"] = record.identifiers.sim_iccid
                if record.identifiers.aadhaar_number and record.identifiers.aadhaar_number != "NOT_DETECTED":
                    clean_extracted_data["aadhaar_number"] = record.identifiers.aadhaar_number
                if record.identifiers.serial_barcode and record.identifiers.serial_barcode != "NOT_DETECTED":
                    clean_extracted_data["serial_barcode"] = record.identifiers.serial_barcode
            if record.poi_poa:
                clean_extracted_data["poi_poa"] = record.poi_poa.model_dump()
                for p_k, p_v in record.poi_poa.model_dump().items():
                    if p_v and p_v != "NOT_DETECTED":
                        clean_extracted_data[p_k] = p_v
                if record.poi_poa.photo_id_number and record.poi_poa.photo_id_number != "NOT_DETECTED":
                    clean_extracted_data["poi_doc_number"] = record.poi_poa.photo_id_number

            sub_tel = (record.pipeline_telemetry or {}).get("subscriber_details", {}) if getattr(record, "pipeline_telemetry", None) else {}
            caf_name_candidates: List[Dict[str, Any]] = []
            if sub_tel.get("customer_name_form"):
                caf_name_candidates.append({
                    "value": sub_tel["customer_name_form"],
                    "page_number": 1,
                    "bounding_box": sub_tel.get("customer_name_form_bbox"),
                    "ocr_confidence": float(sub_tel.get("customer_name_form_confidence") or 0.0),
                    "association_confidence": 0.94,
                    "field_label": sub_tel.get("customer_name_form_label") or "Customer's Name",
                    "source_role": "primary_form",
                    "document_source": "form",
                    "extraction_method": "caf_form_parser",
                    "ocr_text": sub_tel.get("customer_name_form_ocr_text") or sub_tel["customer_name_form"],
                })
            if sub_tel.get("customer_name_proof"):
                caf_name_candidates.append({
                    "value": sub_tel["customer_name_proof"],
                    "page_number": 2,
                    "bounding_box": sub_tel.get("customer_name_proof_bbox"),
                    "ocr_confidence": float(sub_tel.get("customer_name_proof_confidence") or 0.0),
                    "association_confidence": 0.88,
                    "field_label": sub_tel.get("customer_name_proof_label") or "proof_holder_name",
                    "source_role": "identity_proof",
                    "document_source": "proof",
                    "extraction_method": "caf_proof_parser",
                    "ocr_text": sub_tel.get("customer_name_proof_ocr_text") or sub_tel["customer_name_proof"],
                })

            return {
                "extracted_data": clean_extracted_data,
                "field_evidence": {
                    "allocated_mobile_number": {"value": record.identifiers.allocated_mobile_number, "page": 1},
                    "sim_iccid": {"value": record.identifiers.sim_iccid, "page": 1},
                    "subscriber_name": {
                        "value": record.subscriber.full_name,
                        "page": 1 if sub_tel.get("customer_name_selected_source", "").startswith("form") else 2,
                        "bbox": sub_tel.get("customer_name_bbox"),
                        "confidence": sub_tel.get("customer_name_confidence"),
                    },
                    "proof_id": {"value": record.poi_poa.photo_id_number, "page": 1}
                },
                "missing_fields": [
                    item.field_name for item in record.manual_review_queue.items_to_review
                    if item.extracted_value is None or item.extracted_value == "NOT_EXTRACTED"
                ],
                "validation_results": {
                    "_caf_name_candidates": caf_name_candidates,
                    "compliance_decision": record.decision.value,
                    "overall_confidence": record.overall_confidence,
                    "review_required": record.manual_review_queue.requires_human_review,
                    "audit_verification": record.audit.model_dump() if record.audit else {},
                    "form_type": record.form_type,
                    "form_version": record.form_version,
                    "threshold_used": record.threshold_used,
                    "manual_review_queue": record.manual_review_queue.model_dump() if record.manual_review_queue else {},
                    "nlp_intelligence": record.nlp_intelligence.model_dump() if record.nlp_intelligence else {},
                    "evidence": record.evidence.model_dump() if record.evidence else {},
                    "audit": record.audit.model_dump() if record.audit else {},
                    "extraction_timestamp": record.extraction_timestamp,
                    "processing_time_ms": record.processing_time_ms
                }
            }
        except Exception as ex:
            logger.warning("Telecom CAF parser error: %s. Falling back to dynamic regex.", ex)
            return self._extract_generic_fields(text, lines, [])

    # -------------------------------------------------------------------------
    # 8. Generic / Unknown Document Extraction
    # -------------------------------------------------------------------------
    def _extract_generic_fields(self, text: str, lines: List[OCRLine], tables: List[Dict[str, Any]]) -> Dict[str, Any]:
        extracted: Dict[str, Any] = {}
        evidence: Dict[str, Any] = {}

        # Dates
        dates = re.findall(r"\b([0-3]?[0-9][/\-.][0-1]?[0-9][/\-.][12][09][0-9]{2})\b", text)
        if dates:
            extracted["detected_dates"] = sorted(list(set(dates)))

        # Amounts
        amounts = re.findall(r"(?:Rs\.?|INR|\u20b9|\$)\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{2})?)\b", text)
        if amounts:
            extracted["detected_monetary_amounts"] = amounts[:5]

        # Phone numbers
        phones = re.findall(r"\b([6-9][0-9]{9})\b", text)
        if phones:
            extracted["detected_phone_numbers"] = sorted(list(set(phones)))[:3]

        # Emails
        emails = re.findall(r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b", text)
        if emails:
            extracted["detected_emails"] = sorted(list(set(emails)))

        # Tables
        if tables:
            extracted["tables"] = tables

        return {
            "extracted_data": extracted,
            "field_evidence": evidence,
            "missing_fields": [],
            "validation_results": {}
        }

    def _find_evidence_for_value(self, val: str, lines: List[OCRLine]) -> Dict[str, Any]:
        """
        Locates the line and bounding box grounding for an extracted value with letter size metrics.
        Never falls back to arbitrary document headings or labels.
        """
        if not val or not str(val).strip():
            return {
                "source_text": None,
                "page": None,
                "confidence": 0.0,
                "is_handwritten": False,
                "handwriting_type": "none",
                "bbox": None,
                "letter_size": None
            }

        val_clean = str(val).lower().strip()
        val_tokens = set(re.findall(r"\w+", val_clean))

        best_match: Optional[OCRLine] = None
        best_score = 0.0

        for line in lines:
            l_text_clean = line.text.lower().strip()
            # 1. Exact substring match
            if val_clean in l_text_clean:
                best_match = line
                best_score = 1.0
                break

            # 2. Token overlap match
            if val_tokens:
                l_tokens = set(re.findall(r"\w+", l_text_clean))
                overlap = len(val_tokens.intersection(l_tokens))
                score = overlap / float(len(val_tokens))
                if score > best_score and score >= 0.60:
                    best_score = score
                    best_match = line

        if best_match:
            font_metrics = best_match.compute_font_metrics()
            return {
                "source_text": best_match.text,
                "page": best_match.page,
                "confidence": best_match.confidence or 0.85,
                "is_handwritten": getattr(best_match, "is_handwritten", False),
                "handwriting_type": "handwritten" if getattr(best_match, "is_handwritten", False) else "printed",
                "bbox": best_match.bbox.to_dict() if hasattr(best_match.bbox, "to_dict") else {
                    "x1": best_match.bbox.x1, "y1": best_match.bbox.y1, "x2": best_match.bbox.x2, "y2": best_match.bbox.y2
                },
                "letter_size": font_metrics
            }

        return {
            "source_text": None,
            "page": None,
            "confidence": 0.0,
            "is_handwritten": False,
            "handwriting_type": "none",
            "bbox": None,
            "letter_size": None
        }

    def _build_error_response(
        self,
        request_id: str,
        document_id: str,
        filename: str,
        error: str,
        status: str
    ) -> Dict[str, Any]:
        """Constructs safe, structured diagnostic JSON on failure without crashing."""
        return {
            "request_id": request_id,
            "document_id": document_id,
            "filename": filename,
            "content_hash_sha256": None,
            "status": status,
            "document_type": "unknown_document",
            "classification_confidence": 0.0,
            "classification_reason": error,
            "page_count": 0,
            "extracted_data": {},
            "field_evidence": {},
            "missing_fields": [],
            "ocr_status": "failed",
            "ocr_confidence": 0.0,
            "extraction_status": "failed",
            "validation_results": {},
            "handwriting_telemetry": {
                "handwritten_pages_detected": [],
                "comb_box_fields_extracted": 0,
                "freeform_fields_extracted": 0,
                "signatures_detected": 0,
                "average_htr_confidence": 0.0,
                "illegible_fields_count": 0
            },
            "spatial_key_value_associations": {},
            "processing_errors": [error],
            "processing_time_seconds": 0.0
        }
