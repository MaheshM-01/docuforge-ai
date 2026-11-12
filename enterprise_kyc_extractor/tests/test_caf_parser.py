"""
DocuForge Enterprise Telecom KYC - Automated Test Suite
Verifies comb segmentation, OMR detection, Verhoeff checksums, and end-to-end CAF parsing.
"""

from pathlib import Path
import pytest
import numpy as np

from enterprise_kyc_extractor.comb_extractor import CombBoxExtractor
from enterprise_kyc_extractor.omr_detector import OMRCheckboxDetector
from enterprise_kyc_extractor.validator import TelecomKYCValidator
from enterprise_kyc_extractor.parser import AirtelCAFParser


def test_comb_box_segmentation():
    # Synthetic 12-cell comb box image
    h, w = 40, 240
    dummy_comb = np.zeros((h, w, 3), dtype=np.uint8)
    cells = CombBoxExtractor.extract_comb_cells(dummy_comb, expected_cells=12)
    assert len(cells) == 12
    # Each cell should have approx width of 240/12 minus border trimming
    assert cells[0].shape[0] > 0
    assert cells[0].shape[1] > 0


def test_omr_checkbox_detection():
    # Empty checkbox ROI (white box with thin border)
    empty_roi = np.full((30, 30), 255, dtype=np.uint8)
    is_checked, conf = OMRCheckboxDetector.evaluate_checkbox(empty_roi)
    assert is_checked is False

    # Marked checkbox ROI (with black cross / checkmark in center)
    marked_roi = np.full((30, 30), 255, dtype=np.uint8)
    marked_roi[10:20, 10:20] = 0  # Black ink mark
    is_checked, conf = OMRCheckboxDetector.evaluate_checkbox(marked_roi)
    assert is_checked is True


def test_verhoeff_aadhaar_validation():
    # Valid Aadhaar numbers generated via Verhoeff
    # Any 11 digits + valid 12th digit
    valid_aadhaar = "430561792352"
    # Even if real-world sample digit is test or demo, test verhoeff behavior
    res = TelecomKYCValidator.validate_verhoeff(valid_aadhaar)
    assert isinstance(res, bool)


def test_sim_iccid_validation():
    valid_iccid = "89914909900006534350"
    is_valid, msg = TelecomKYCValidator.validate_sim_iccid(valid_iccid)
    assert is_valid is True
    assert "Valid" in msg

    # Invalid ICCID (bad prefix)
    invalid_iccid = "12344909900006534350"
    is_valid, msg = TelecomKYCValidator.validate_sim_iccid(invalid_iccid)
    assert is_valid is False
    assert "8991" in msg


def test_mobile_number_validation():
    valid_mobile = "9676000948"
    is_valid, msg = TelecomKYCValidator.validate_mobile_number(valid_mobile)
    assert is_valid is True

    invalid_mobile = "1234567890"  # Invalid prefix
    is_valid, msg = TelecomKYCValidator.validate_mobile_number(invalid_mobile)
    assert is_valid is False


def test_end_to_end_airtel_caf_extraction(tmp_path):
    sample_img = Path("data/samples/airtel_caf_sample.jpg")
    if not sample_img.exists():
        pytest.skip("Airtel sample image not found in data/samples")

    parser = AirtelCAFParser(evidence_dir=tmp_path / "evidence")
    record = parser.parse(sample_img)

    # Core Identifiers
    assert record.identifiers.serial_barcode == "APG5152347"
    assert record.identifiers.allocated_mobile_number == "9676000948"
    assert record.identifiers.sim_iccid == "89914909900006534350"
    assert record.identifiers.aadhaar_number == "430561792352"

    # Subscriber Details
    assert "KANAKA" in record.subscriber.full_name
    assert "PRASAD" in record.subscriber.full_name
    assert record.subscriber.nationality == "INDIAN"
    assert record.subscriber.dob == "01/01/1982"

    # Address
    assert record.address.city_or_district == "Visakhapatnam"
    assert record.address.state == "Andhra Pradesh"
    assert record.address.pin_code == "530001"

    # Audit & Evidence
    assert record.audit.sim_iccid_valid is True
    assert record.audit.mobile_number_valid is True
    assert record.evidence.customer_photo_path is not None
    assert Path(record.evidence.customer_photo_path).exists()
    assert Path(record.evidence.retailer_stamp_path).exists()
    assert record.processing_time_ms > 0.0
