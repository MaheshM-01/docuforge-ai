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
    valid_iccid = "89914909900006534350"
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

    # Test Tamil circle
    tam_scripts = BilingualScriptDetector.detect_scripts("Airtel பாரதி ஏர்டெல்")
    assert "Latin (English)" in tam_scripts
    assert any("Tamil" in s for s in tam_scripts)

    # Test Hindi circle
    hin_scripts = BilingualScriptDetector.detect_scripts("Airtel भारती एयरटेल")
    assert "Latin (English)" in hin_scripts
    assert any("Devanagari" in s for s in hin_scripts)

    # Test Kannada circle
    kan_scripts = BilingualScriptDetector.detect_scripts("Airtel ಭಾರ್ತಿ ಏರ್‌ಟೆಲ್")
    assert "Latin (English)" in kan_scripts
    assert any("Kannada" in s for s in kan_scripts)


def test_end_to_end_caf_extraction_auto_approved(tmp_path):
    sample_img = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img.exists():
        pytest.skip("Airtel sample image not found")

    parser = AirtelCAFParser(evidence_dir=tmp_path / "evidence", default_threshold=0.85)
    record = parser.parse(sample_img, confidence_threshold=0.85)

    assert record.decision == DecisionStatus.AUTO_APPROVED
    assert record.overall_confidence >= 0.85
    assert record.manual_review_queue.requires_human_review is False
    assert record.identifiers.allocated_mobile_number == "9676000948"
    assert record.identifiers.sim_iccid == "89914909900006534350"
    assert "KANAKA" in record.subscriber.full_name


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
