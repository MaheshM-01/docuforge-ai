"""
Universal AI Document Intelligence Platform — Tier 1 Rule-Based Classifier
High-precision keyword matching, regex pattern recognition, and layout heuristics
for document and page classification.
"""

import re
from typing import Dict, List, Tuple, Optional, Any
from classification.models import (
    DocumentClass,
    PageClass,
    ClassCandidate,
    ClassifierTier,
    PageClassificationResult,
)
from configs.logging_config import logger


# -------------------------------------------------------------------------
# Regex Signatures
# -------------------------------------------------------------------------
REGEX_PATTERNS = {
    "pan_card": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "aadhaar_card": re.compile(
        r"\b(?:[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}|[xX]{4}[\s-]?[xX]{4}[\s-]?\d{4}|\d{4}[\s-]\d{4}[\s-]\d{4})\b"
    ),
    "passport_mrz": re.compile(r"P<[A-Z]{3}[A-Z0-9<]+"),
    "passport_number": re.compile(
        r"(?i)\b(?:passport|pass\s*no\.?|passport\s*no\.?|passport\s*number)[\s.:#-]*([A-Z][0-9]{7})\b"
    ),
    "voter_id_epic": re.compile(r"\b[A-Z]{3}[0-9]{7}\b"),
    "ifsc_code": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "gstin": re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}\b"),
    "cin": re.compile(r"\b[UL]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}\b"),
}

# -------------------------------------------------------------------------
# Keyword Signatures for Document Types
# -------------------------------------------------------------------------
DOCUMENT_KEYWORDS: Dict[DocumentClass, Dict[str, float]] = {
    DocumentClass.AADHAAR_CARD: {
        "aadhaar": 0.35,
        "unique identification authority of india": 0.45,
        "uidai": 0.35,
        "mera aadhaar": 0.35,
        "enrolment no": 0.25,
        "enrollment no": 0.25,
        "enrolment": 0.20,
        "enrollment": 0.20,
        "your aadhaar no": 0.40,
        "aadhaar no": 0.35,
        "government of india": 0.15,
        "vid": 0.15,
        "help@uidai.gov.in": 0.30,
        "www.uidai.gov.in": 0.30,
        "male": 0.10,
        "female": 0.10,
        "year of birth": 0.15,
    },
    DocumentClass.PAN_CARD: {
        "income tax department": 0.45,
        "permanent account number": 0.45,
        "govt. of india": 0.20,
        "father's name": 0.20,
        "signature": 0.10,
        "incometaxindia.gov.in": 0.30,
        "pan card": 0.35,
    },
    DocumentClass.PASSPORT: {
        "passport": 0.40,
        "republic of india": 0.35,
        "type p": 0.30,
        "code ind": 0.30,
        "given name": 0.20,
        "place of birth": 0.20,
        "place of issue": 0.20,
        "date of expiry": 0.20,
        "national status": 0.20,
    },
    DocumentClass.DRIVING_LICENCE: {
        "driving licence": 0.45,
        "driving license": 0.45,
        "form 7": 0.30,
        "union of india": 0.25,
        "transport department": 0.30,
        "licence no": 0.30,
        "dl no": 0.30,
        "motor vehicle": 0.25,
        "valid till": 0.20,
        "badge no": 0.20,
    },
    DocumentClass.BANK_STATEMENT: {
        "account statement": 0.40,
        "statement of account": 0.40,
        "transaction history": 0.35,
        "opening balance": 0.30,
        "closing balance": 0.30,
        "account number": 0.20,
        "ifsc": 0.20,
        "debit": 0.15,
        "credit": 0.15,
        "cheque no": 0.15,
        "withdrawal": 0.15,
        "deposit": 0.15,
    },
    DocumentClass.INVOICE: {
        "tax invoice": 0.45,
        "invoice no": 0.35,
        "invoice date": 0.30,
        "bill to": 0.25,
        "ship to": 0.25,
        "gstin": 0.25,
        "hsn/sac": 0.25,
        "hsn code": 0.25,
        "cgst": 0.20,
        "sgst": 0.20,
        "igst": 0.20,
        "total amount": 0.20,
        "taxable value": 0.20,
    },
    DocumentClass.RECEIPT: {
        "payment receipt": 0.45,
        "receipt no": 0.40,
        "received with thanks": 0.35,
        "cash receipt": 0.35,
        "acknowledgement receipt": 0.35,
        "amount paid": 0.25,
        "payment mode": 0.20,
        "transaction id": 0.20,
    },
    DocumentClass.APPLICATION_FORM: {
        "customer application form": 0.45,
        "customer relationship form": 0.45,
        "caf no": 0.40,
        "crf no": 0.40,
        "subscriber": 0.25,
        "applicant name": 0.25,
        "tariff plan": 0.25,
        "sim no": 0.30,
        "imsi": 0.30,
        "proof of identity": 0.20,
        "proof of address": 0.20,
        "telecom": 0.20,
        "prepaid": 0.20,
        "postpaid": 0.20,
        "demographic details": 0.20,
        "connection type": 0.20,
        "mobile number portability": 0.25,
    },
    DocumentClass.AGREEMENT_CONTRACT: {
        "this agreement": 0.40,
        "memorandum of understanding": 0.45,
        "between the parties": 0.35,
        "terms of agreement": 0.35,
        "whereas": 0.25,
        "in witness whereof": 0.35,
        "indemnity": 0.25,
        "jurisdiction": 0.20,
        "confidentiality": 0.20,
        "lease agreement": 0.45,
        "service level agreement": 0.45,
    },
    DocumentClass.EDUCATIONAL_CERTIFICATE: {
        "board of secondary education": 0.45,
        "university": 0.35,
        "degree of bachelor": 0.45,
        "marks sheet": 0.40,
        "statement of marks": 0.40,
        "grade card": 0.35,
        "provisional certificate": 0.40,
        "roll no": 0.25,
        "cgpa": 0.30,
        "academic year": 0.25,
        "passed the examination": 0.35,
    },
    DocumentClass.MEDICAL_DOCUMENT: {
        "prescription": 0.45,
        "hospital": 0.30,
        "patient name": 0.30,
        "diagnosis": 0.35,
        "rx": 0.30,
        "dosage": 0.30,
        "discharge summary": 0.45,
        "consultant": 0.25,
        "clinical notes": 0.35,
        "opd": 0.25,
        "ipd": 0.25,
    },
    DocumentClass.BUSINESS_DOCUMENT: {
        "certificate of incorporation": 0.45,
        "memorandum of association": 0.45,
        "articles of association": 0.45,
        "board resolution": 0.40,
        "gst registration": 0.40,
        "form reg-06": 0.45,
        "cin": 0.30,
        "registrar of companies": 0.40,
        "partnership deed": 0.45,
    },
    DocumentClass.RESUME: {
        "curriculum vitae": 0.45,
        "resume": 0.40,
        "work experience": 0.35,
        "professional experience": 0.35,
        "technical skills": 0.35,
        "education": 0.30,
        "employment history": 0.35,
        "projects": 0.25,
        "certifications": 0.25,
        "career objective": 0.30,
        "github.com": 0.25,
        "linkedin.com": 0.25,
    },
    DocumentClass.VOTER_ID: {
        "election commission of india": 0.45,
        "elector's photo identity card": 0.45,
        "identity card": 0.35,
        "epic no": 0.40,
        "elector's name": 0.35,
        "assembly constituency": 0.35,
        "parliamentary constituency": 0.30,
        "electoral registration officer": 0.35,
    },
    DocumentClass.AIRTEL_CAF: {
        "bharti airtel": 0.45,
        "customer application form": 0.40,
        "customer acquisition form": 0.45,
        "customer relationship form": 0.45,
        "customerrelationshipform": 0.45,
        "customeracquisitionform": 0.45,
        "bhartiairtel": 0.45,
        "bart aiktel": 0.40,
        "airtel prepaid": 0.40,
        "airtel postpaid": 0.40,
        "sim iccid": 0.35,
        "msisdn": 0.35,
        "retailer stamp": 0.30,
        "caf no": 0.35,
        "crf no": 0.35,
        "services opted": 0.25,
    },
}

# -------------------------------------------------------------------------
# Keyword Signatures for Page Categories
# -------------------------------------------------------------------------
PAGE_KEYWORDS: Dict[PageClass, Dict[str, float]] = {
    PageClass.IDENTITY_DOCUMENT: {
        "aadhaar": 0.35,
        "unique identification": 0.35,
        "permanent account number": 0.35,
        "income tax department": 0.35,
        "passport": 0.35,
        "republic of india": 0.30,
        "driving licence": 0.35,
        "election commission of india": 0.40,
        "voter id": 0.40,
        "epic no": 0.40,
        "identity card": 0.30,
    },
    PageClass.APPLICATION_FORM: {
        "customer application form": 0.45,
        "customer relationship form": 0.45,
        "caf no": 0.40,
        "personal details": 0.25,
        "applicant": 0.25,
        "subscriber details": 0.25,
        "form no": 0.25,
        "mobile number": 0.20,
    },
    PageClass.TERMS_AND_CONDITIONS: {
        "terms and conditions": 0.50,
        "terms & conditions": 0.50,
        "general terms": 0.40,
        "definitions and interpretation": 0.35,
        "governing law": 0.30,
        "disclaimer": 0.30,
        "limitation of liability": 0.35,
        "clauses": 0.30,
    },
    PageClass.TARIFF_PRICING: {
        "tariff": 0.40,
        "tariff sheet": 0.45,
        "plan details": 0.35,
        "rental charges": 0.35,
        "pulse rate": 0.35,
        "call charges": 0.35,
        "data quota": 0.35,
        "roaming charges": 0.35,
        "myplan": 0.40,
        "monthly rental": 0.35,
    },
    PageClass.NOC: {
        "no objection certificate": 0.50,
        "noc": 0.40,
        "to whomsoever it may concern": 0.35,
        "we hereby confirm": 0.30,
        "on behalf of": 0.25,
        "corporate authorization": 0.40,
        "letter of authorization": 0.40,
    },
    PageClass.BANK_DETAILS: {
        "bank details": 0.40,
        "cancelled cheque": 0.45,
        "account number": 0.30,
        "ifsc code": 0.35,
        "micr": 0.35,
        "bank branch": 0.30,
        "account holder": 0.30,
        "mandate": 0.35,
    },
    PageClass.SIGNATURE_PAGE: {
        "signature of applicant": 0.45,
        "signature of customer": 0.45,
        "authorized signatory": 0.40,
        "seal & signature": 0.40,
        "affix stamp": 0.40,
        "date & place": 0.25,
        "signed by": 0.30,
        "witness signature": 0.35,
    },
    PageClass.SUPPORTING_ATTACHMENT: {
        "proof of identity": 0.35,
        "proof of address": 0.35,
        "poi / poa": 0.35,
        "supporting document": 0.35,
        "enclosure": 0.30,
        "attachment": 0.30,
        "self attested": 0.35,
    },
    PageClass.INVOICE_DETAILS: {
        "tax invoice": 0.40,
        "invoice no": 0.35,
        "line items": 0.35,
        "item description": 0.30,
        "taxable value": 0.30,
        "total amount": 0.30,
        "gstin": 0.25,
    },
}


class RuleBasedClassifier:
    """
    Deterministic rule-based document and page classifier.
    Combines keyword density, exact regex matches, and document structure cues.
    """

    def __init__(self):
        logger.info("Initializing RuleBasedClassifier with compiled regex patterns and keyword dictionaries.")

    def extract_patterns(self, text: str) -> Dict[str, str]:
        """Detect key regex patterns in text."""
        detected = {}
        for name, pattern in REGEX_PATTERNS.items():
            match = pattern.search(text)
            if match:
                detected[name] = match.group(0)
        return detected

    def classify(self, text: str, page_number: int = 1) -> PageClassificationResult:
        """
        Classify a single page using rules and regex.
        Returns a PageClassificationResult with confidence and evidence.
        """
        if not text or not text.strip():
            return PageClassificationResult(
                page_number=page_number,
                predicted_page_class=PageClass.UNKNOWN_PAGE,
                predicted_document_class=DocumentClass.UNKNOWN_UNSUPPORTED,
                confidence=0.0,
                tier_used=ClassifierTier.TIER_1_RULE,
                top_candidates=[
                    ClassCandidate(candidate_class=DocumentClass.UNKNOWN_UNSUPPORTED.value, confidence=0.0)
                ],
                reason="Empty or unreadable text content",
            )

        text_lower = text.lower()
        patterns = self.extract_patterns(text)

        # ---------------------------------------------------------
        # 1. Document Class Scoring
        # ---------------------------------------------------------
        doc_scores: Dict[DocumentClass, float] = {cls: 0.0 for cls in DocumentClass}
        matched_doc_keywords: Dict[DocumentClass, List[str]] = {cls: [] for cls in DocumentClass}

        for doc_cls, kw_dict in DOCUMENT_KEYWORDS.items():
            for kw, weight in kw_dict.items():
                if kw in text_lower:
                    doc_scores[doc_cls] += weight
                    matched_doc_keywords[doc_cls].append(kw)

        # Apply strong regex pattern boosts
        if "pan_card" in patterns:
            doc_scores[DocumentClass.PAN_CARD] += 0.50
        if "aadhaar_card" in patterns:
            doc_scores[DocumentClass.AADHAAR_CARD] += 0.40
        # Passport boost strictly requires MRZ or contextual pattern + corroborating passport keywords
        passport_corroborators = [
            kw for kw in matched_doc_keywords[DocumentClass.PASSPORT]
            if kw != "passport"
        ]
        if "passport_mrz" in patterns:
            doc_scores[DocumentClass.PASSPORT] += 0.50
        elif "passport_number" in patterns and len(passport_corroborators) >= 1:
            doc_scores[DocumentClass.PASSPORT] += 0.50
        if "ifsc_code" in patterns:
            doc_scores[DocumentClass.BANK_STATEMENT] += 0.30
        if "gstin" in patterns:
            doc_scores[DocumentClass.INVOICE] += 0.30
            doc_scores[DocumentClass.BUSINESS_DOCUMENT] += 0.20
        if "cin" in patterns:
            doc_scores[DocumentClass.BUSINESS_DOCUMENT] += 0.45

        # Normalize doc scores to [0.0, 1.0] max
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        best_doc_cls, best_doc_raw = sorted_docs[0]
        doc_confidence = min(round(best_doc_raw, 3), 0.99) if best_doc_raw > 0 else 0.0

        # Build top candidates
        top_doc_candidates = [
            ClassCandidate(
                candidate_class=cls.value,
                confidence=min(round(score, 3), 0.99),
                evidence=matched_doc_keywords[cls],
            )
            for cls, score in sorted_docs[:3]
            if score > 0
        ]
        if not top_doc_candidates:
            top_doc_candidates.append(
                ClassCandidate(candidate_class=DocumentClass.UNKNOWN_UNSUPPORTED.value, confidence=0.0)
            )

        # ---------------------------------------------------------
        # 2. Page Class Scoring
        # ---------------------------------------------------------
        page_scores: Dict[PageClass, float] = {cls: 0.0 for cls in PageClass}
        matched_page_keywords: Dict[PageClass, List[str]] = {cls: [] for cls in PageClass}

        for page_cls, kw_dict in PAGE_KEYWORDS.items():
            for kw, weight in kw_dict.items():
                if kw in text_lower:
                    page_scores[page_cls] += weight
                    matched_page_keywords[page_cls].append(kw)

        # Boost identity document if ID patterns match
        if any(k in patterns for k in ["pan_card", "aadhaar_card", "passport_mrz", "voter_id_epic"]):
            page_scores[PageClass.IDENTITY_DOCUMENT] += 0.40

        # Boost signature page if signature keywords appear
        has_sig_hint = bool(re.search(r"\b(signature|sign here|affix stamp|authorized signatory|seal)\b", text_lower))
        if has_sig_hint:
            page_scores[PageClass.SIGNATURE_PAGE] += 0.25

        sorted_pages = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)
        best_page_cls, best_page_raw = sorted_pages[0]
        page_confidence = min(round(best_page_raw, 3), 0.99) if best_page_raw > 0 else 0.0

        # Correlation between document class and page class
        if best_doc_cls in (DocumentClass.AADHAAR_CARD, DocumentClass.PAN_CARD, DocumentClass.PASSPORT, DocumentClass.DRIVING_LICENCE):
            if page_scores[PageClass.IDENTITY_DOCUMENT] > 0.15 or best_page_cls == PageClass.UNKNOWN_PAGE:
                best_page_cls = PageClass.IDENTITY_DOCUMENT
                page_confidence = max(page_confidence, doc_confidence)

        # Fallback to unknown if confidence is too low
        final_doc_cls = best_doc_cls if doc_confidence >= 0.30 else DocumentClass.UNKNOWN_UNSUPPORTED
        final_page_cls = best_page_cls if page_confidence >= 0.25 else PageClass.UNKNOWN_PAGE
        final_confidence = doc_confidence if final_doc_cls != DocumentClass.UNKNOWN_UNSUPPORTED else 0.0

        reason_parts = []
        if matched_doc_keywords[best_doc_cls]:
            reason_parts.append(f"Keywords: {', '.join(matched_doc_keywords[best_doc_cls][:4])}")
        if patterns:
            reason_parts.append(f"Patterns: {', '.join(patterns.keys())}")
        reason_str = " | ".join(reason_parts) if reason_parts else "No strong matching rules"

        return PageClassificationResult(
            page_number=page_number,
            predicted_page_class=final_page_cls,
            predicted_document_class=final_doc_cls,
            confidence=final_confidence,
            tier_used=ClassifierTier.TIER_1_RULE,
            top_candidates=top_doc_candidates,
            reason=reason_str,
            matched_keywords=matched_doc_keywords.get(best_doc_cls, []),
            extracted_patterns=patterns,
            has_signature_stamp_hint=has_sig_hint,
        )
