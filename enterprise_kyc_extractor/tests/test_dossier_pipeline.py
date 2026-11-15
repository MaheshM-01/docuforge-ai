"""
Unit and Integration Test Suite for Multi-Page Telecom KYC Dossier & Cross-Document Verification
Tests OMR competitive logic, PyMuPDF rasterization, Voter ID / Aadhaar / PAN extractors,
and cross-document entity reconciliation.
"""

from pathlib import Path
import numpy as np
import pytest

from enterprise_kyc_extractor.dynamic_extractor import DynamicFieldExtractor
from enterprise_kyc_extractor.omr_detector import OMRCheckboxDetector
from enterprise_kyc_extractor.models.schemas import (
    SubscriberStatus,
    Gender,
    IDProofType,
    ExtractedIDProof,
    AirtelCAFRecord,
    SubscriberPersonalDetails,
    AddressDetails,
    IdentityAndAddressProof,
    TelecomIdentifiers,
)
from enterprise_kyc_extractor.dossier.rasterizer import DossierRasterizer
from enterprise_kyc_extractor.dossier.classifier import IDProofClassifier
from enterprise_kyc_extractor.dossier.extractors.voter_id import VoterIDExtractor
from enterprise_kyc_extractor.dossier.extractors.aadhaar import AadhaarExtractor
from enterprise_kyc_extractor.dossier.extractors.pan import PANExtractor
from enterprise_kyc_extractor.dossier.reconciliation import CrossDocumentReconciliationService
from enterprise_kyc_extractor.dossier.pipeline import TelecomDossierPipeline


SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
PDF_SAMPLE = SAMPLES_DIR / "1316_8897583778.pdf"
CAF_SAMPLE = SAMPLES_DIR / "airtel_caf_sample.jpg"


# =========================================================================
# 1. OMR COMPETITIVE SELECTION TESTS
# =========================================================================

def test_omr_individual_selected_on_sample_caf():
    """Verifies that airtel_caf_sample.jpg resolves to Individual (NOT Corporate)."""
    import cv2
    img = cv2.imread(str(CAF_SAMPLE))
    assert img is not None, "Failed to load airtel_caf_sample.jpg"

    dyn = DynamicFieldExtractor()
    status, conf = dyn.extract_omr_status(img)
    assert status == SubscriberStatus.INDIVIDUAL
    assert conf >= 0.85


def test_omr_gender_male_selected_on_sample_caf():
    """Verifies that airtel_caf_sample.jpg resolves to Male."""
    import cv2
    img = cv2.imread(str(CAF_SAMPLE))
    assert img is not None

    dyn = DynamicFieldExtractor()
    gender, conf = dyn.extract_omr_gender(img)
    assert gender == Gender.MALE
    assert conf >= 0.80


def test_omr_evaluate_checkbox_v2_metrics():
    """Tests evaluate_checkbox_v2 returns all 4 metrics (marked, conf, density, stroke)."""
    omr = OMRCheckboxDetector()
    synthetic_patch = np.full((30, 30, 3), 240, dtype=np.uint8)
    # Draw dark tick mark
    import cv2
    cv2.line(synthetic_patch, (8, 15), (14, 24), (20, 20, 20), 2)
    cv2.line(synthetic_patch, (14, 24), (24, 6), (20, 20, 20), 2)

    is_marked, conf, density, stroke = omr.evaluate_checkbox_v2(synthetic_patch)
    assert is_marked is True
    assert density > 0.05
    assert stroke > 0.0


# =========================================================================
# 2. PDF RASTERIZATION & ID CLASSIFICATION TESTS
# =========================================================================

def test_rasterize_two_page_pdf():
    """Tests pure in-memory rasterization of 1316_8897583778.pdf into 2 pages."""
    if not PDF_SAMPLE.exists():
        pytest.skip("PDF sample 1316_8897583778.pdf not found")

    pages = DossierRasterizer.rasterize(PDF_SAMPLE)
    assert len(pages) == 2
    assert pages[0].shape[0] > 1000
    assert pages[1].shape[0] > 1000


def test_classify_voter_id_page_2():
    """Tests autonomous classification of Page 2 as VOTER_ID."""
    if not PDF_SAMPLE.exists():
        pytest.skip("PDF sample not found")

    pages = DossierRasterizer.rasterize(PDF_SAMPLE)
    doc_type, conf, raw_ocr = IDProofClassifier.classify_page(pages[1], page_num=2)
    assert doc_type == IDProofType.VOTER_ID
    assert conf >= 0.70


# =========================================================================
# 3. SPECIALIZED EXTRACTORS TESTS
# =========================================================================

def test_voter_id_extractor_entities():
    """Tests VoterIDExtractor on Page 2 of sample PDF."""
    if not PDF_SAMPLE.exists():
        pytest.skip("PDF sample not found")

    pages = DossierRasterizer.rasterize(PDF_SAMPLE)
    extractor = VoterIDExtractor()
    proof = extractor.extract(pages[1], page_number=2)

    assert proof.doc_type == IDProofType.VOTER_ID
    assert proof.doc_number_masked == "AP312130191711"
    assert "MADHUSUDAN RAO" in proof.holder_name.upper()
    assert "PADMA RAO" in (proof.father_or_husband_name or "").upper()
    assert proof.is_address_bearing is True
    assert proof.address is not None
    assert "FATHEMAIDAN" in proof.address.upper()


def test_aadhaar_section_29_masking():
    """Tests that Aadhaar extractor masks the first 8 digits (XXXXXXXX1234)."""
    extractor = AadhaarExtractor()
    # Mock text with Aadhaar
    raw_ocr = "GOVERNMENT OF INDIA\nJohn Doe\nDOB: 01/01/1990\n4305 6179 2352\nMale\nAddress: 123 Main St 500001"
    blank_img = np.zeros((100, 100, 3), dtype=np.uint8)
    proof = extractor.extract(blank_img, page_number=2, raw_ocr=raw_ocr)

    assert proof.doc_type == IDProofType.AADHAAR
    assert proof.doc_number_masked.startswith("XXXXXXXX")
    assert proof.doc_number_masked.endswith("2352")
    # Verify no raw 12-digit number leaks into excerpt
    assert "430561792352" not in proof.raw_ocr_excerpt_sanitized


def test_pan_extractor_non_address():
    """Tests that PAN extractor marks is_address_bearing as False."""
    extractor = PANExtractor()
    raw_ocr = "INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nABCDE1234F\nRajesh Kumar\nSuresh Kumar\n01/01/1985"
    blank_img = np.zeros((100, 100, 3), dtype=np.uint8)
    proof = extractor.extract(blank_img, page_number=2, raw_ocr=raw_ocr)

    assert proof.doc_type == IDProofType.PAN
    assert proof.doc_number_masked == "ABCDE1234F"
    assert proof.is_address_bearing is False
    assert proof.address is None


# =========================================================================
# 4. CROSS-DOCUMENT RECONCILIATION TESTS
# =========================================================================

def test_cross_document_matching_exact():
    """Tests exact name and father name matching."""
    from enterprise_kyc_extractor.parser import AirtelCAFParser
    parser = AirtelCAFParser()
    caf = parser.parse(CAF_SAMPLE)
    caf.subscriber.full_name = "KANAKA PRASAD VADDADI"
    caf.subscriber.father_or_husband_name = "VADDADI ESWARA RAO"
    caf.poi_poa.photo_id_number = "430561792352"
    caf.poi_poa.address_proof_number = "430561792352"

    proof = ExtractedIDProof(
        page_number=2,
        doc_type=IDProofType.AADHAAR,
        doc_number_masked="XXXXXXXX2352",
        holder_name="KANAKA PRASAD VADDADI",
        father_or_husband_name="VADDADI ESWARA RAO",
        address="17-26-4/2 Kodi Ramdasu Veedhi AVN College Visakhapatnam Andhra Pradesh 530001",
        confidence=0.95,
        is_address_bearing=True,
        raw_ocr_excerpt_sanitized="sample"
    )

    report = CrossDocumentReconciliationService.reconcile(caf, [proof])
    assert report.verdict == "AUTO_APPROVED"
    assert report.name_similarity_score == 1.0
    assert report.name_match_status == "EXACT_MATCH"
    assert report.father_name_similarity_score == 1.0
    assert report.id_number_matches_caf_poi is True


def test_cross_document_matching_fraud_flag():
    """Tests that a completely mismatched person name triggers FRAUD_FLAG_REJECTED."""
    from enterprise_kyc_extractor.parser import AirtelCAFParser
    parser = AirtelCAFParser()
    caf = parser.parse(CAF_SAMPLE)
    caf.subscriber.full_name = "Rajesh Sharma"
    caf.subscriber.father_or_husband_name = "Kishore Sharma"

    impostor_proof = ExtractedIDProof(
        page_number=2,
        doc_type=IDProofType.VOTER_ID,
        doc_number_masked="AP312130191711",
        holder_name="V P Madhusudan Rao",
        father_or_husband_name="N Padma Rao",
        confidence=0.95,
        is_address_bearing=True,
        raw_ocr_excerpt_sanitized="sample"
    )

    report = CrossDocumentReconciliationService.reconcile(caf, [impostor_proof])
    assert report.verdict == "FRAUD_FLAG_REJECTED"
    assert report.name_similarity_score < 0.50
    assert len(report.discrepancies) > 0


# =========================================================================
# 5. END-TO-END DOSSIER PIPELINE INTEGRATION TEST
# =========================================================================

def test_end_to_end_dossier_pipeline():
    """Tests complete processing of 1316_8897583778.pdf."""
    if not PDF_SAMPLE.exists():
        pytest.skip("PDF sample not found")

    pipeline = TelecomDossierPipeline()
    dossier = pipeline.process_dossier(PDF_SAMPLE)

    assert dossier.total_pages == 2
    assert dossier.caf_record is not None
    assert dossier.caf_record.identifiers.subscriber_status == SubscriberStatus.INDIVIDUAL
    assert len(dossier.attached_id_proofs) == 1
    assert dossier.attached_id_proofs[0].doc_type == IDProofType.VOTER_ID
    assert dossier.cross_document_match is not None
    assert dossier.cross_document_match.verdict == "AUTO_APPROVED"
    assert dossier.cross_document_match.overall_cross_match_score >= 0.85
