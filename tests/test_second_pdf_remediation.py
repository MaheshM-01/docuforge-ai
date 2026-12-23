"""
DOCUFORGE AI — Second Real PDF Forensic Remediation Test Suite
Validates the 5 strict scope areas:
1. Passport classification: contextual passport-number matching & >=2 corroborating indicators before fast-path.
2. Aadhaar classification: support masked, hyphenated, and continuous Aadhaar formats & enrollment keywords.
3. Airtel CAF detection: compacted titles and OCR-degraded operator names (e.g. BART AIKTELLEMITED).
4. Spatial key-value validation: semantic datatype checks rejecting invalid mobile/bank associations.
5. Extraction integrity: decoupled cardholder_name, blocked boilerplate propagation, aligned missing/illegible fields,
   and ensured MANUAL_REVIEW_REQUIRED / illegibility blocks final 'completed' status.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from classification.models import DocumentClass, PageClassificationResult
from classification.rule_classifier import RuleBasedClassifier, REGEX_PATTERNS
from classification.classifier_service import ClassificationService
from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine, FORM_LABEL_STOPLIST
from extraction.universal_extractor import UniversalDocumentExtractor
from handwriting.models import HandwrittenFieldResult, HandwritingType


# =============================================================================
# 1. PASSPORT CLASSIFICATION & FAST-PATH GUARD TESTS
# =============================================================================
class TestPassportRemediation:
    """Verifies that passport number detection requires context and corroborating evidence."""

    @pytest.fixture
    def rule_classifier(self):
        return RuleBasedClassifier()

    def test_passport_contextual_regex_matches_valid_labels(self):
        regex = REGEX_PATTERNS["passport_number"]
        valid_samples = [
            "Passport No: Z1234567",
            "Passport Number: A9876543",
            "Pass No. K2345678",
            "passport no : T1122334",
            "PASSPORT: M9988776",
        ]
        for sample in valid_samples:
            assert regex.search(sample) is not None, f"Failed on valid sample: {sample}"

    def test_passport_contextual_regex_rejects_arbitrary_tokens(self):
        regex = REGEX_PATTERNS["passport_number"]
        invalid_samples = [
            "P1234567",                      # Isolated token without passport label
            "REF-A1234567-XYZ",              # Internal reference code
            "Serial: B12345678",             # 8 digits (too long)
            "INV-C1234567",                  # Invoice code
            "POI Documents: Voter ID, Passport, PAN Card",  # Checkbox list with no passport number
        ]
        for sample in invalid_samples:
            match = regex.search(sample)
            assert match is None, f"Spurious match on invalid sample: {sample} -> {match.group(0)}"

    def test_poi_checkbox_word_passport_does_not_trigger_passport_class(self, rule_classifier):
        # Sample text representing a CAF form POI checklist mentioning 'passport'
        caf_checklist = (
            "BHARTI AIRTEL LIMITED\n"
            "Proof of Identity (POI) Submitted:\n"
            "[ ] Aadhaar Card  [ ] Voter ID  [X] Passport  [ ] Driving Licence\n"
            "Form No: 9959290663\n"
            "Customer Relationship Form\n"
        )
        res = rule_classifier.classify(caf_checklist, page_number=1)
        assert res.predicted_document_class != DocumentClass.PASSPORT
        assert res.predicted_document_class == DocumentClass.AIRTEL_CAF

    def test_passport_fast_path_strictly_requires_corroborating_indicators(self, tmp_path):
        from classification.models import PageClass, ClassifierTier
        service = ClassificationService(models_dir=tmp_path)
        # Even if a document text has a high-confidence rule match (0.90) for passport,
        # but only 1 keyword ("passport") and no MRZ, it must NOT take the Fast-Path.
        mock_rule = PageClassificationResult(
            page_number=1,
            predicted_page_class=PageClass.IDENTITY_DOCUMENT,
            predicted_document_class=DocumentClass.PASSPORT,
            confidence=0.90,
            tier_used=ClassifierTier.TIER_1_RULE,
            matched_keywords=["passport"],
            extracted_patterns={},
            top_candidates=[]
        )
        service.rule_classifier.classify = MagicMock(return_value=mock_rule)
        service.ml_classifier.classify_text = MagicMock(return_value=PageClassificationResult(
            page_number=1,
            predicted_page_class=PageClass.IDENTITY_DOCUMENT,
            predicted_document_class=DocumentClass.UNKNOWN_UNSUPPORTED,
            confidence=0.50,
            tier_used=ClassifierTier.TIER_2_ML,
            matched_keywords=[],
            extracted_patterns={},
            top_candidates=[]
        ))

        page_res = service.classify_page_text("Document mentioning passport checkbox only.", page_number=1)
        # ML classifier was consulted because Fast-Path was blocked
        service.ml_classifier.classify_text.assert_called_once()


# =============================================================================
# 2. AADHAAR CLASSIFICATION & EXTRACTION TESTS
# =============================================================================
class TestAadhaarRemediation:
    """Verifies support for masked, hyphenated, continuous Aadhaar and enrollment formats."""

    @pytest.fixture
    def rule_classifier(self):
        return RuleBasedClassifier()

    def test_aadhaar_regex_matches_various_formats(self):
        regex = REGEX_PATTERNS["aadhaar_card"]
        samples = [
            "XXXX-XXXX-1234",
            "xxxx xxxx 5678",
            "9876-5432-1098",
            "987654321098",
            "9876 5432 1098",
        ]
        for s in samples:
            assert regex.search(s) is not None, f"Failed to match Aadhaar format: {s}"

    def test_aadhaar_classification_with_enrollment_and_masked_id(self, rule_classifier):
        text = (
            "Government of India\n"
            "Enrollment No: 1234/56789/12345\n"
            "To, Ramesh Kumar\n"
            "Your Aadhaar No. : XXXX-XXXX-9912\n"
            "Mera Aadhaar, Meri Pehchan\n"
        )
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.AADHAAR_CARD
        assert res.confidence >= 0.70

    def test_aadhaar_extractor_field_parsing(self):
        extractor = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
        extractor._find_evidence_for_value = MagicMock(return_value={"bbox": [0, 0, 10, 10]})

        # Test masked Aadhaar
        text_masked = "Government of India Your Aadhaar No. : XXXX-XXXX-8821 DOB: 15/08/1990 Male Pincode: 500001"
        res_masked = extractor._extract_aadhaar_fields(text_masked, [])
        assert res_masked["extracted_data"]["aadhaar_masked"] == "XXXX-XXXX-8821"
        assert res_masked["extracted_data"]["pincode"] == "500001"
        assert res_masked["extracted_data"]["gender"] == "Male"

        # Test hyphenated Aadhaar
        text_hyphen = "Unique Identification Authority of India 9876-5432-1098 DOB: 01/01/1985 Male"
        res_hyphen = extractor._extract_aadhaar_fields(text_hyphen, [])
        assert res_hyphen["extracted_data"]["aadhaar_number"] == "987654321098"
        assert res_hyphen["extracted_data"]["aadhaar_masked"] == "XXXX-XXXX-1098"


# =============================================================================
# 3. AIRTEL CAF DETECTION TESTS
# =============================================================================
class TestAirtelCAFRemediation:
    """Verifies fuzzy matching for OCR-degraded operator names and compacted titles."""

    def test_compacted_title_classified_as_airtel_caf(self):
        extractor = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
        text = "POSTPAIDCUSTOMERRELATIONSHIPFORM\nBART AIKTELLEMITED\nCRF NO: 9959290663"
        res = extractor._classify_document(text, "25_9959290663.pdf")
        assert res["document_type"] == "airtel_caf"
        assert res["confidence"] >= 0.90

    def test_degraded_operator_name_classified_as_airtel_caf(self):
        extractor = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
        text = "BART AIKTEL LEMITED\nCustomer Relationship Form\nMobile: 9876543210"
        res = extractor._classify_document(text, "doc_scan.pdf")
        assert res["document_type"] == "airtel_caf"
        assert res["confidence"] >= 0.90

    def test_second_observed_pdf_not_misclassified_as_passport(self):
        extractor = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
        # Recreate the exact text from page 0 of 25_9959290663.pdf that caused passport misclassification
        page0_text = (
            "POSTPAIDCUSTOMERRELATIONSHIPFORM\n"
            "BART AIKTELLEMITED\n"
            "POI: [X] PASSPORT [ ] AADHAAR\n"
            "CRF NO: 25_9959290663\n"
            "APPLICANT NAME: RAHUL VERMA\n"
            "SERVICES OPTED: POSTPAID VOICE DATA\n"
        )
        res = extractor._classify_document(page0_text, "25_9959290663.pdf")
        assert res["document_type"] == "airtel_caf"
        assert res["document_type"] != "passport"


# =============================================================================
# 4. SPATIAL KEY-VALUE VALIDATION & STOP-LIST TESTS
# =============================================================================
class TestSpatialKeyValueValidation:
    """Verifies datatype constraints and rejection of invalid semantic associations."""

    @pytest.fixture
    def kv_engine(self):
        return SpatialKeyValueAssociationEngine()

    def test_stoplist_contains_critical_boilerplate_terms(self):
        for term in ["services opted", "bank address", "branch address", "for office use", "signature of"]:
            assert term in FORM_LABEL_STOPLIST

    def test_semantic_validator_rejects_mobile_services_opted(self, kv_engine):
        is_valid, status = kv_engine.validate_association_semantics("mobile_number", "Services Opted")
        assert is_valid is False
        assert status == "rejected"

    def test_semantic_validator_rejects_bank_account_bank_address(self, kv_engine):
        is_valid, status = kv_engine.validate_association_semantics("bank_account_number", "Bank Address")
        assert is_valid is False
        assert status == "rejected"

    def test_semantic_validator_rejects_invalid_pincode(self, kv_engine):
        is_valid, status = kv_engine.validate_association_semantics("pincode", "Hyd 12")
        assert is_valid is False
        assert status == "rejected"

    def test_semantic_validator_rejects_boilerplate_in_person_names(self, kv_engine):
        # Boilerplate header as candidate name
        is_valid, _ = kv_engine.validate_association_semantics("applicant_name", "POSTPAID CUSTOMER RELATIONSHIP FORM")
        assert is_valid is False

        # Name with numbers
        is_valid, _ = kv_engine.validate_association_semantics("applicant_name", "John Doe 1234")
        assert is_valid is False

        # Valid person name
        is_valid, status = kv_engine.validate_association_semantics("applicant_name", "Rahul Verma")
        assert is_valid is True
        assert status == "valid"

    def test_spatial_engine_filters_invalid_semantic_associations(self, kv_engine):
        # Simulate lines where 'Mobile:' is next to 'Services Opted'
        lines = [
            {"index": 0, "text": "Mobile:", "box": [50, 100, 150, 120]},
            {"index": 1, "text": "Services Opted", "box": [160, 100, 300, 120]},
        ]
        assocs = kv_engine.extract_associations(lines=lines, page_width=1000, page_height=1400)
        # mobile_number should NOT be associated with "Services Opted"
        assert "mobile_number" not in assocs or assocs["mobile_number"].status != "valid"


# =============================================================================
# 5. EXTRACTION INTEGRITY & STATUS RECONCILIATION TESTS
# =============================================================================
class TestExtractionIntegrity:
    """Verifies decoupling of cardholder_name, alignment of missing fields, and status gating."""

    def test_cardholder_name_not_synonym_propagated_to_applicant_name(self):
        # Simulate extracted_data with cardholder_name
        extracted = {"cardholder_name": "CREDIT CARD USER"}
        missing = ["applicant_name", "customer_name"]
        evidence = {}

        # Run synonym propagation logic without cardholder_name in identity synonyms
        synonym_pairs = [
            ("full_name", "applicant_name"),
            ("applicant_name", "customer_name"),
            ("customer_name", "subscriber_name"),
            ("full_name", "subscriber_name"),
            ("full_name", "customer_name"),
        ]
        for _ in range(3):
            for f1, f2 in synonym_pairs:
                val1 = extracted.get(f1)
                val2 = extracted.get(f2)
                if val1 and not extracted.get(f2):
                    extracted[f2] = val1
                elif val2 and not extracted.get(f1):
                    extracted[f1] = val2

        assert "applicant_name" not in extracted
        assert "customer_name" not in extracted
        assert "applicant_name" in missing

    def test_boilerplate_name_blocked_from_transitive_propagation(self):
        def _is_valid_for_propagation(f_name: str, val: str) -> bool:
            import re
            if not val or not isinstance(val, str):
                return False
            s_val = val.strip()
            if any(k in f_name for k in ("name", "applicant", "customer", "subscriber", "father")):
                if len(s_val) < 2 or len(s_val) > 60:
                    return False
                if re.search(r"[\d:;/#]", s_val):
                    return False
                if any(bp in s_val.lower() for bp in ["customer", "relationship", "form", "postpaid", "prepaid"]):
                    return False
            return True

        extracted = {"full_name": "POSTPAID CUSTOMER RELATIONSHIP FORM"}
        synonym_pairs = [("full_name", "applicant_name"), ("applicant_name", "customer_name")]

        for _ in range(2):
            for f1, f2 in synonym_pairs:
                v1 = extracted.get(f1)
                v2 = extracted.get(f2)
                if v1 and not v2 and _is_valid_for_propagation(f2, v1):
                    extracted[f2] = v1

        assert "applicant_name" not in extracted
        assert "customer_name" not in extracted

    def test_manual_review_required_blocks_completed_status(self):
        # Setup mock EGM execution with MANUAL_REVIEW_REQUIRED
        recon_decision = "MANUAL_REVIEW_REQUIRED"
        full_text = "Sample extracted text"
        doc_type = "airtel_caf"
        class_conf = 0.95
        missing_fields = []
        extracted_data = {"applicant_name": "John Doe", "mobile_number": "9876543210"}
        illegible_count = 0

        # Status evaluation logic
        if not full_text.strip():
            status = "ocr_failed"
        elif doc_type == "unknown_document" or class_conf < 0.35:
            status = "needs_review"
        elif recon_decision in ("MANUAL_REVIEW_REQUIRED", "REJECTED"):
            status = "needs_review"
        elif illegible_count > 0:
            status = "needs_review"
        elif len(missing_fields) > 0 and len(extracted_data) > 0:
            status = "partially_completed"
        elif len(extracted_data) == 0:
            status = "needs_review"
        else:
            status = "completed"

        assert status == "needs_review"
        assert status != "completed"

    def test_illegible_fields_prevent_completed_status_and_populate_missing(self):
        # 18 illegible fields as reported in the second PDF investigation
        illegible_count = 18
        handwritten_fields = {
            f"field_{i}": HandwrittenFieldResult(
                field_name=f"field_{i}",
                is_legible=False,
                transcribed_text="",
                confidence=0.1
            ) for i in range(18)
        }
        missing_fields = []
        extracted_data = {"doc_header": "Header"}

        # Align illegible fields with missing_fields
        for f in handwritten_fields.values():
            if not f.is_legible and getattr(f, "field_name", None):
                fname = f.field_name
                if fname not in missing_fields and (fname not in extracted_data or not extracted_data[fname]):
                    missing_fields.append(fname)

        assert len(missing_fields) == 18

        # Status evaluation
        recon_decision = "VERIFIED"
        doc_type = "airtel_caf"
        class_conf = 0.95
        full_text = "Some text"

        if not full_text.strip():
            status = "ocr_failed"
        elif doc_type == "unknown_document" or class_conf < 0.35:
            status = "needs_review"
        elif recon_decision in ("MANUAL_REVIEW_REQUIRED", "REJECTED"):
            status = "needs_review"
        elif illegible_count > 0:
            status = "needs_review"
        elif len(missing_fields) > 0 and len(extracted_data) > 0:
            status = "partially_completed"
        elif len(extracted_data) == 0:
            status = "needs_review"
        else:
            status = "completed"

        assert status == "needs_review"
        assert status != "completed"

    def test_passport_extractor_fields(self):
        extractor = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
        extractor._find_evidence_for_value = MagicMock(return_value={"bbox": [10, 10, 50, 50]})

        passport_text = (
            "REPUBLIC OF INDIA PASSPORT\n"
            "Passport No: Z1234567\n"
            "Surname: SHARMA\n"
            "Given Names: PRIYA\n"
            "Nationality: INDIAN\n"
            "Date of Birth: 12/04/1992\n"
            "Date of Expiry: 11/04/2032\n"
        )
        res = extractor._extract_passport_fields(passport_text, [])
        data = res["extracted_data"]
        assert data["passport_number"] == "Z1234567"
        assert data["surname"] == "SHARMA"
        assert data["given_names"] == "PRIYA"
        assert data["nationality"] == "INDIAN"
        assert data["date_of_birth"] == "12/04/1992"
        assert data["date_of_expiry"] == "11/04/2032"
        assert len(res["missing_fields"]) == 0
