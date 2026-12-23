"""
Universal AI Document Intelligence Platform — Classification Engine Test Suite
Tests Tier 1 (Rules/Regex), Tier 2 (ML TF-IDF), Multi-Document Packet Separation,
Confidence Gating, and Real PDF Classification Integration.
"""

import pytest
from pathlib import Path
import pymupdf as fitz

from classification.models import (
    DocumentClass,
    PageClass,
    ClassifierTier,
    PageClassificationResult,
    DocumentGroup,
    PacketSeparationResult,
    ClassificationResult,
)
from classification.rule_classifier import RuleBasedClassifier
from classification.ml_classifier import MachineLearningClassifier
from classification.packet_splitter import PacketSplitter
from classification.classifier_service import ClassificationService


@pytest.fixture(scope="module")
def shared_models_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("ml_models")


@pytest.fixture
def rule_classifier():
    return RuleBasedClassifier()


@pytest.fixture
def ml_classifier(shared_models_dir):
    return MachineLearningClassifier(models_dir=shared_models_dir)


@pytest.fixture
def packet_splitter():
    return PacketSplitter()


@pytest.fixture
def classification_service(shared_models_dir):
    return ClassificationService(models_dir=shared_models_dir)


class TestTier1RuleClassifier:
    """Tests for Tier 1 Deterministic & Regex Classification."""

    def test_aadhaar_classification(self, rule_classifier):
        text = "Government of India Unique Identification Authority of India 9876 5432 1098 Mera Aadhaar"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.AADHAAR_CARD
        assert res.confidence >= 0.70
        assert "aadhaar_card" in res.extracted_patterns

    def test_pan_card_classification(self, rule_classifier):
        text = "INCOME TAX DEPARTMENT GOVT OF INDIA PERMANENT ACCOUNT NUMBER ABCDE1234F FATHER'S NAME"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.PAN_CARD
        assert res.confidence >= 0.80
        assert res.extracted_patterns.get("pan_card") == "ABCDE1234F"

    def test_passport_classification(self, rule_classifier):
        text = "REPUBLIC OF INDIA PASSPORT TYPE P CODE IND J1234567 P<INDSHARMA<<RAHUL<<<<<<<<<<<<<<<<<<<<"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.PASSPORT
        assert res.confidence >= 0.80
        assert "passport_mrz" in res.extracted_patterns

    def test_driving_licence_classification(self, rule_classifier):
        text = "UNION OF INDIA DRIVING LICENCE TRANSPORT DEPARTMENT FORM 7 LICENCE NO DL-0420110012345 MOTOR VEHICLE"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.DRIVING_LICENCE
        assert res.confidence >= 0.70

    def test_bank_statement_classification(self, rule_classifier):
        text = "STATE BANK OF INDIA ACCOUNT STATEMENT TRANSACTION HISTORY OPENING BALANCE CLOSING BALANCE IFSC SBIN0001234 DEBIT CREDIT"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.BANK_STATEMENT
        assert res.confidence >= 0.70
        assert res.extracted_patterns.get("ifsc_code") == "SBIN0001234"

    def test_invoice_classification(self, rule_classifier):
        text = "TAX INVOICE INVOICE NO INV-2026-001 BILL TO GSTIN 29ABCDE1234F1Z5 HSN/SAC CGST SGST TOTAL AMOUNT"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.INVOICE
        assert res.confidence >= 0.70
        assert res.extracted_patterns.get("gstin") == "29ABCDE1234F1Z5"

    def test_receipt_classification(self, rule_classifier):
        text = "PAYMENT RECEIPT RECEIPT NO RCP-999 RECEIVED WITH THANKS FROM AMOUNT PAID RS 5000 CASH RECEIPT TRANSACTION ID"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.RECEIPT
        assert res.confidence >= 0.60

    def test_application_form_classification(self, rule_classifier):
        text = "CUSTOMER APPLICATION FORM CAF NO 8143419058 SUBSCRIBER DEMOGRAPHIC DETAILS PREPAID TARIFF PLAN SIM NO IMSI"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.APPLICATION_FORM
        assert res.confidence >= 0.70

    def test_contract_agreement_classification(self, rule_classifier):
        text = "THIS AGREEMENT ENTERED INTO BETWEEN THE PARTIES MEMORANDUM OF UNDERSTANDING WHEREAS IN WITNESS WHEREOF INDEMNITY"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.AGREEMENT_CONTRACT
        assert res.confidence >= 0.70

    def test_educational_certificate_classification(self, rule_classifier):
        text = "BOARD OF SECONDARY EDUCATION STATEMENT OF MARKS ROLL NO DEGREE OF BACHELOR UNIVERSITY GRADE CGPA PASSED"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.EDUCATIONAL_CERTIFICATE
        assert res.confidence >= 0.70

    def test_medical_document_classification(self, rule_classifier):
        text = "HOSPITAL PRESCRIPTION PATIENT NAME DIAGNOSIS RX DOSAGE DISCHARGE SUMMARY CLINICAL NOTES OPD IPD"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.MEDICAL_DOCUMENT
        assert res.confidence >= 0.70

    def test_business_document_classification(self, rule_classifier):
        text = "CERTIFICATE OF INCORPORATION REGISTRAR OF COMPANIES CIN U72200DL2020PTC123456 MEMORANDUM OF ASSOCIATION"
        res = rule_classifier.classify(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.BUSINESS_DOCUMENT
        assert res.confidence >= 0.70
        assert "cin" in res.extracted_patterns

    def test_empty_or_unknown_text(self, rule_classifier):
        res = rule_classifier.classify("", page_number=1)
        assert res.predicted_document_class == DocumentClass.UNKNOWN_UNSUPPORTED
        assert res.confidence == 0.0

        res_gibberish = rule_classifier.classify("xyzzy blorp qwerty 12345", page_number=1)
        assert res_gibberish.predicted_document_class == DocumentClass.UNKNOWN_UNSUPPORTED
        assert res_gibberish.confidence == 0.0


class TestTier2MLClassifier:
    """Tests for Tier 2 Scikit-Learn TF-IDF + LogisticRegression Classification."""

    def test_ml_prediction_aadhaar(self, ml_classifier):
        text = "Government of India UIDAI resident unique identification enrollment card"
        res = ml_classifier.classify_text(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.AADHAAR_CARD
        assert res.confidence > 0.0
        assert len(res.top_candidates) == 3

    def test_ml_prediction_invoice(self, ml_classifier):
        text = "Commercial billing document supplier tax invoice gst rate taxable value total payable"
        res = ml_classifier.classify_text(text, page_number=1)
        assert res.predicted_document_class == DocumentClass.INVOICE
        assert res.confidence > 0.0

    def test_ml_page_classification_terms(self, ml_classifier):
        text = "general terms and conditions dispute resolution limitation of liability arbitration"
        res = ml_classifier.classify_text(text, page_number=1)
        assert res.predicted_page_class == PageClass.TERMS_AND_CONDITIONS


class TestPacketSplitter:
    """Tests for Multi-Document Packet Boundary Detection & Splitting."""

    def test_multi_document_packet_separation_example(self, packet_splitter):
        """
        Tests the exact prompt specification:
        Page 1: Application Form
        Page 2: Application Form
        Page 3: Aadhaar Card
        Page 4: PAN Card
        Page 5: Terms & Conditions
        Expected:
        Packet 1: Application Form (Pages 1-2)
        Packet 2: Aadhaar Card (Page 3)
        Packet 3: PAN Card (Page 4)
        Packet 4: Terms & Conditions (Page 5)
        """
        page_results = [
            PageClassificationResult(
                page_number=1,
                predicted_page_class=PageClass.APPLICATION_FORM,
                predicted_document_class=DocumentClass.APPLICATION_FORM,
                confidence=0.92,
                tier_used=ClassifierTier.TIER_1_RULE,
            ),
            PageClassificationResult(
                page_number=2,
                predicted_page_class=PageClass.APPLICATION_FORM,
                predicted_document_class=DocumentClass.APPLICATION_FORM,
                confidence=0.88,
                tier_used=ClassifierTier.TIER_1_RULE,
            ),
            PageClassificationResult(
                page_number=3,
                predicted_page_class=PageClass.IDENTITY_DOCUMENT,
                predicted_document_class=DocumentClass.AADHAAR_CARD,
                confidence=0.95,
                tier_used=ClassifierTier.TIER_1_RULE,
            ),
            PageClassificationResult(
                page_number=4,
                predicted_page_class=PageClass.IDENTITY_DOCUMENT,
                predicted_document_class=DocumentClass.PAN_CARD,
                confidence=0.96,
                tier_used=ClassifierTier.TIER_1_RULE,
            ),
            PageClassificationResult(
                page_number=5,
                predicted_page_class=PageClass.TERMS_AND_CONDITIONS,
                predicted_document_class=DocumentClass.AGREEMENT_CONTRACT,
                confidence=0.89,
                tier_used=ClassifierTier.TIER_1_RULE,
            ),
        ]

        sep_result = packet_splitter.separate_packets(page_results, base_document_id="airtel_envelope")

        assert sep_result.is_multi_document is True
        assert sep_result.total_pages == 5
        assert len(sep_result.packets) == 4
        assert sep_result.transition_points == [3, 4, 5]

        # Check Packet 1 (Application Form, Pages 1-2)
        pkt1 = sep_result.packets[0]
        assert pkt1.document_class == DocumentClass.APPLICATION_FORM
        assert pkt1.page_start == 1
        assert pkt1.page_end == 2
        assert pkt1.page_numbers == [1, 2]

        # Check Packet 2 (Aadhaar Card, Page 3)
        pkt2 = sep_result.packets[1]
        assert pkt2.document_class == DocumentClass.AADHAAR_CARD
        assert pkt2.page_start == 3
        assert pkt2.page_end == 3
        assert pkt2.page_numbers == [3]

        # Check Packet 3 (PAN Card, Page 4)
        pkt3 = sep_result.packets[2]
        assert pkt3.document_class == DocumentClass.PAN_CARD
        assert pkt3.page_start == 4
        assert pkt3.page_end == 4
        assert pkt3.page_numbers == [4]

        # Check Packet 4 (Agreement / Terms, Page 5)
        pkt4 = sep_result.packets[3]
        assert pkt4.document_class == DocumentClass.AGREEMENT_CONTRACT
        assert pkt4.page_start == 5
        assert pkt4.page_end == 5
        assert pkt4.page_numbers == [5]

    def test_single_document_no_transitions(self, packet_splitter):
        page_results = [
            PageClassificationResult(
                page_number=1,
                predicted_page_class=PageClass.INVOICE_DETAILS,
                predicted_document_class=DocumentClass.INVOICE,
                confidence=0.91,
                tier_used=ClassifierTier.TIER_1_RULE,
            )
        ]
        res = packet_splitter.separate_packets(page_results, base_document_id="inv_123")
        assert res.is_multi_document is False
        assert len(res.packets) == 1
        assert res.packets[0].page_numbers == [1]
        assert res.packets[0].document_class == DocumentClass.INVOICE


class TestClassificationServiceMaster:
    """End-to-End integration tests for Master ClassificationService."""

    def test_fast_path_routing(self, classification_service):
        text = "INCOME TAX DEPARTMENT GOVT OF INDIA PERMANENT ACCOUNT NUMBER ABCDE1234F"
        page_res = classification_service.classify_page_text(text, page_number=1)
        assert page_res.tier_used == ClassifierTier.TIER_1_RULE
        assert page_res.predicted_document_class == DocumentClass.PAN_CARD
        assert page_res.confidence >= 0.75

    def test_unknown_document_manual_review_trigger(self, classification_service, tmp_path):
        # Create a mock 1-page PDF with gibberish
        pdf_path = tmp_path / "unknown_doc.pdf"
        doc = fitz.open()
        p = doc.new_page(width=612, height=792)
        p.insert_text((50, 50), "xyzzy blorp random gibberish 99999 lorem ipsum")
        doc.save(str(pdf_path))
        doc.close()

        res = classification_service.classify_pdf_file(pdf_path)
        assert res.overall_document_class == DocumentClass.UNKNOWN_UNSUPPORTED
        assert res.requires_manual_review is True
        assert len(res.review_reasons) > 0

    def test_multi_page_pdf_classification(self, classification_service, tmp_path):
        # Create a multi-page PDF: Page 1 = Application Form, Page 2 = PAN Card
        pdf_path = tmp_path / "multi_doc.pdf"
        doc = fitz.open()

        # Page 1: Application Form
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((50, 50), "Airtel Customer Application Form CAF No 8143419058 Subscriber Details Prepaid")

        # Page 2: PAN Card
        p2 = doc.new_page(width=612, height=792)
        p2.insert_text((50, 50), "Income Tax Department Govt of India Permanent Account Number ABCDE1234F Father Name")

        doc.save(str(pdf_path))
        doc.close()

        res = classification_service.classify_pdf_file(pdf_path)
        assert res.packet_separation.is_multi_document is True
        assert len(res.packet_separation.packets) == 2
        assert res.packet_separation.packets[0].document_class == DocumentClass.APPLICATION_FORM
        assert res.packet_separation.packets[1].document_class == DocumentClass.PAN_CARD
        assert res.overall_document_class == DocumentClass.APPLICATION_FORM  # Primary anchor
        assert res.requires_manual_review is False
