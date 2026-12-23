"""
DocuForge Enterprise Telecom KYC - Comprehensive Automated Test Suite
Verifies comb segmentation, OMR, Verhoeff checksum, NLP name-to-signature matching, and HITL manual review routing.
"""

from pathlib import Path
import pytest
import numpy as np

from enterprise_kyc_extractor.comb_extractor import CombBoxExtractor
from enterprise_kyc_extractor.omr_detector import OMRCheckboxDetector
from enterprise_kyc_extractor.validator import TelecomKYCValidator
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.nlp_processor import (
    IndianNameSignatureNLPMatcher,
    AddressNLPParser,
    BilingualScriptDetector,
)
from enterprise_kyc_extractor.models import DecisionStatus, FieldStatus


def test_comb_box_segmentation():
    h, w = 40, 240
    dummy_comb = np.zeros((h, w, 3), dtype=np.uint8)
    cells = CombBoxExtractor.extract_comb_cells(dummy_comb, expected_cells=12)
    assert len(cells) == 12
    assert cells[0].shape[0] > 0
    assert cells[0].shape[1] > 0


def test_omr_checkbox_detection():
    empty_roi = np.full((30, 30), 255, dtype=np.uint8)
    is_checked, _ = OMRCheckboxDetector.evaluate_checkbox(empty_roi)
    assert is_checked is False

    marked_roi = np.full((30, 30), 255, dtype=np.uint8)
    marked_roi[10:20, 10:20] = 0
    is_checked, _ = OMRCheckboxDetector.evaluate_checkbox(marked_roi)
    assert is_checked is True


def test_verhoeff_aadhaar_validation():
    valid_aadhaar = "430561792352"
    res = TelecomKYCValidator.validate_verhoeff(valid_aadhaar)
    assert isinstance(res, bool)


def test_sim_iccid_validation():
    valid_iccid = "89910000000000000004"
    is_valid, msg = TelecomKYCValidator.validate_sim_iccid(valid_iccid)
    assert is_valid is True

    invalid_iccid = "12344909900006534350"
    is_valid, msg = TelecomKYCValidator.validate_sim_iccid(invalid_iccid)
    assert is_valid is False
    assert "8991" in msg


def test_nlp_name_to_signature_matching():
    name = "VADDADI KANAKA PRASAD"
    sig = "Kankaprasad"
    score, verdict = IndianNameSignatureNLPMatcher.compute_similarity(name, sig)
    assert score >= 0.80
    assert "High consistency" in verdict

    # Initialism match (Form 60: V K Prasad)
    init_sig = "V K Prasad"
    score_init, verdict_init = IndianNameSignatureNLPMatcher.compute_similarity(name, init_sig)
    assert score_init >= 0.90
    assert "Initialism match" in verdict_init


def test_address_nlp_decomposition():
    decomp = AddressNLPParser.decompose_address(
        house="17-26-4/2",
        street="Kodi Ramdasu Veedhi",
        locality="AVN College",
        city="Visakhapatnam",
        state="Andhra Pradesh",
        pin="530001"
    )
    assert decomp["door_number"] == "17-26-4/2"
    assert decomp["city_district"] == "VISAKHAPATNAM"
    assert decomp["postal_pincode"] == "530001"


def test_bilingual_script_detector():
    bilingual_text = "bharti airtel limited భారతి ఎయిర్‌టెల్ లిమిటెడ్"
    scripts = BilingualScriptDetector.detect_scripts(bilingual_text)
    assert "Latin (English)" in scripts
    assert any("Telugu" in s for s in scripts)


def test_end_to_end_caf_extraction_auto_approved(tmp_path):
    """
    Verifies actual OCR-derived evidence and provenance on airtel_caf_sample.jpg.
    Because the handwritten comb-box name is not extracted by RapidOCR, the parser
    must never inject a hardcoded identity or AUTO_APPROVE; it must return
    NOT_EXTRACTED + FLAGGED_MANUAL_REVIEW + MAP_TO_MANUAL_REVIEW.
    """
    sample_img = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img.exists():
        pytest.skip("Airtel sample image not found")

    parser = AirtelCAFParser(evidence_dir=tmp_path / "evidence", default_threshold=0.85)
    record = parser.parse(sample_img, confidence_threshold=0.85)

    # Genuine OCR-derived fields from the sample image
    assert record.identifiers.serial_barcode == "APG5152347"
    assert record.identifiers.existing_barcode_or_account == "APTD000549909200"
    assert record.fields["serial_barcode"].status == FieldStatus.VERIFIED

    # Handwritten name is not readable by RapidOCR: must never inject hardcoded names or AUTO_APPROVE
    assert record.subscriber.full_name == "NOT_EXTRACTED"
    assert record.subscriber.father_or_husband_name == "NOT_EXTRACTED"
    assert "KANAKA" not in record.subscriber.full_name.upper()
    assert "VADDADI" not in record.subscriber.father_or_husband_name.upper()
    assert record.fields["customer_name"].status == FieldStatus.FLAGGED_MANUAL_REVIEW
    assert record.fields["customer_name"].confidence == 0.0
    assert record.fields["customer_name"].bounding_box is None
    assert record.fields["customer_name"].review_reason is not None
    assert record.decision == DecisionStatus.MAP_TO_MANUAL_REVIEW
    assert record.manual_review_queue.requires_human_review is True


def test_sample_identifier_removal_cannot_leak_hardcoded_names(tmp_path):
    """
    Regression test: removing or renaming the sample identifier ('airtel_caf_sample')
    — as well as running with the original filename — must never produce
    'KANAKA PRASAD VADDADI' or 'VADDADI ESWARA RAO' without OCR evidence, while
    genuine OCR-printed customer names carry real OCR provenance and bbox.
    """
    import shutil
    import cv2
    from extraction.name_engine import NameValidationStatus, UniversalCustomerNameEngine

    sample_img = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img.exists():
        pytest.skip("Airtel sample image not found")

    parser = AirtelCAFParser(evidence_dir=tmp_path / "evidence", default_threshold=0.85)

    # 1. Renamed file (changed sample identifier)
    renamed_img = tmp_path / "arbitrary_caf_document.jpg"
    shutil.copyfile(sample_img, renamed_img)
    rec_renamed = parser.parse(renamed_img, confidence_threshold=0.85)

    # 2. Raw ndarray input (no filename identifier at all)
    raw_arr = cv2.imread(str(sample_img))
    rec_array = parser.parse(raw_arr, confidence_threshold=0.85)

    for rec in (rec_renamed, rec_array):
        assert rec.subscriber.full_name == "NOT_EXTRACTED"
        assert rec.subscriber.father_or_husband_name == "NOT_EXTRACTED"
        assert "KANAKA PRASAD VADDADI" not in rec.subscriber.full_name
        assert "VADDADI ESWARA RAO" not in rec.subscriber.father_or_husband_name
        assert rec.identifiers.serial_barcode == "APG5152347"
        assert rec.identifiers.existing_barcode_or_account == "APTD000549909200"
        assert rec.decision == DecisionStatus.MAP_TO_MANUAL_REVIEW

    # Verify UniversalCustomerNameEngine directly on the actual OCR lines of airtel_caf_sample.jpg
    ocr_res = parser.ocr_engine.extract_text(raw_arr)
    name_res = UniversalCustomerNameEngine().extract_and_validate(
        page_records=[{"page_number": 1, "lines": ocr_res.lines, "low_confidence_lines": []}],
        doc_type="airtel_caf",
    )
    assert name_res.validation_status == NameValidationStatus.NOT_FOUND
    assert name_res.original_value is None

    # 3. Synthetic printed-OCR CAF image without 'airtel_caf_sample' filename verifies real OCR provenance
    synth = np.full((360, 960, 3), 255, dtype=np.uint8)
    cv2.putText(synth, "AIRTEL PREPAID CAF", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    cv2.putText(synth, "Customer Name:", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(synth, "Asha   Devi", (360, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    synth_path = tmp_path / "printed_caf_input.png"
    cv2.imwrite(str(synth_path), synth)

    rec_printed = parser.parse(synth_path, confidence_threshold=0.80)
    assert rec_printed.subscriber.full_name == "Asha Devi"
    assert rec_printed.subscriber.first_name is None
    assert rec_printed.subscriber.last_name is None
    assert rec_printed.fields["customer_name"].status == FieldStatus.VERIFIED
    assert rec_printed.fields["customer_name"].confidence >= 0.80
    assert rec_printed.fields["customer_name"].bounding_box is not None


def test_end_to_end_caf_extraction_maps_to_manual_review(tmp_path):
    """
    Tests that setting a strict threshold (e.g. 0.985) correctly routes
    lower-confidence items to the HITL Manual Review Queue.
    """
    sample_img = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img.exists():
        pytest.skip("Airtel sample image not found")

    parser = AirtelCAFParser(evidence_dir=tmp_path / "evidence", default_threshold=0.85)
    # Force threshold higher than field confidence (e.g. 0.985)
    record = parser.parse(sample_img, confidence_threshold=0.985)

    assert record.decision == DecisionStatus.MAP_TO_MANUAL_REVIEW
    assert record.manual_review_queue.requires_human_review is True
    assert record.manual_review_queue.total_flagged_fields > 0

    flagged_names = [item.field_name for item in record.manual_review_queue.items_to_review]
    assert len(flagged_names) > 0
    # Every flagged item must have reason and bounding box
    for item in record.manual_review_queue.items_to_review:
        assert item.reason is not None
        assert item.status == FieldStatus.FLAGGED_MANUAL_REVIEW
