"""Focused regression tests for targeted field accuracy improvements:
1. alternate_contact_no (alt_phone) OCR-variant anchor matching & primary-mobile isolation
2. state anchor matching, declaration exclusion, and Stage 3D validation
3. _identify_unresolved_page1_fields coverage for state and alt_phone
"""

from types import SimpleNamespace
import numpy as np

from extraction.universal_extractor import (
    _corroborate_stage3d_field_value,
    _identify_unresolved_page1_fields,
)
from handwriting.qwen_comb_fallback import (
    _FIELD_ANCHOR_SPECS,
    _locate_anchor_field_roi,
)


def _line(text: str, x: float, y: float, w: float, h: float, conf: float = 0.85):
    return SimpleNamespace(text=text, confidence=conf, bbox_processed=(x, y, w, h))


def _spec_map():
    return dict(_FIELD_ANCHOR_SPECS)


def test_alt_phone_anchor_matches_ocr_variants_and_skips_blank_row():
    img = np.full((1200, 1656, 3), 255, dtype=np.uint8)
    # Row 1 (y=885) is blank; Row 2 (y=1033) has handwritten digits in x=1220..1530
    for sx in range(1225, 1520, 22):
        img[1040:1068, sx:sx + 3] = 20
        img[1052:1055, sx:sx + 10] = 20

    lines = [
        _line("Altenate/LandlineNoa88o/ero5050", 830, 885, 380, 26, conf=0.69),
        _line("Aitemate/Landine No.", 823, 1033, 380, 28, conf=0.72),
    ]
    roi = _locate_anchor_field_roi(img, lines, [], "alt_phone", _spec_map()["alt_phone"])
    assert roi is not None
    assert roi["anchor_bbox"]["y1"] >= 1030


def test_alt_phone_corroboration_and_duplicate_rejection():
    ok, val, src = _corroborate_stage3d_field_value("alt_phone", "9000000004", "")
    assert ok is False
    assert val == "9000000004"
    assert src is None

    ok2, val2, src2 = _corroborate_stage3d_field_value("alt_phone", "12345", "")
    assert ok2 is False
    assert val2 is None


def test_state_anchor_matches_state_label_and_excludes_declaration_noise():
    state_re = _spec_map()["state"]
    assert state_re.search("State:")
    assert state_re.search("State/UT:")
    assert state_re.search("State*:")

    img = np.full((1000, 1656, 3), 255, dtype=np.uint8)
    for sx in range(815, 900, 18):
        img[755:780, sx:sx + 3] = 20
        img[765:768, sx:sx + 10] = 20
    lines = [
        _line("stated above is true", 310, 400, 200, 20, conf=0.90),
        _line("State:", 740, 753, 63, 25, conf=0.78),
        _line("Pin:", 1270, 757, 49, 22, conf=0.73),
    ]
    roi = _locate_anchor_field_roi(img, lines, [], "state", state_re)
    assert roi is not None
    assert roi["anchor_text"] == "State:"
    assert roi["roi_bbox"]["x2"] <= 1270


def test_state_validation_accepts_ap_and_rejects_noise():
    ok, val, _ = _corroborate_stage3d_field_value("state", "AP.", "")
    assert ok is False
    assert val == "AP"

    ok2, val2, _ = _corroborate_stage3d_field_value("state", "XY", "")
    assert ok2 is False
    assert val2 is None

    ok3, val3, src3 = _corroborate_stage3d_field_value("state", "Andhra Pradesh", "Address: Andhra Pradesh 523286")
    assert ok3 is True
    assert val3 == "Andhra Pradesh"
    assert src3 == "page2_proof_state_match"


def test_identify_unresolved_includes_missing_state_and_alt_phone():
    unres = _identify_unresolved_page1_fields(
        {
            "customer_name": "R. RAVI",
            "father_or_husband_name": "R. MOHAN KRISHNA",
            "dob": "01/01/1980",
            "pin_code": "500001",
            "aadhaar_number": "900000000006",
            "allocated_mobile_number": "9000000011",
            "alternate_contact_no": None,
            "state": "NOT_EXTRACTED",
            "sim_iccid": "8991000000000000009U",
        },
        page1_lines=[],
        page2_text="",
    )
    assert "alt_phone" in unres
    assert "state" in unres


def test_alt_phone_merged_anchor_box_recovers_trailing_digits_roi():
    img = np.full((1200, 1560, 3), 255, dtype=np.uint8)
    for sx in range(1225, 1520, 22):
        img[1040:1070, sx:sx + 3] = 20
        img[1052:1055, sx:sx + 10] = 20
    lines = [
        _line("Aitemate/Landine No./a88 so/rgo5gs 9000000007", 823, 1033, 716, 51, conf=0.72),
    ]
    roi = _locate_anchor_field_roi(img, lines, [], "alt_phone", _spec_map()["alt_phone"])
    assert roi is not None
    assert roi["roi_bbox"]["x1"] < 1260
    assert roi["roi_bbox"]["x2"] >= 1500
