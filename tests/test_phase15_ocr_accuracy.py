"""Focused Phase 15 regression tests for generalized DOB anchor OCR-variant
matching and same-row right-label boundary isolation."""

import numpy as np
from types import SimpleNamespace

from handwriting.qwen_comb_fallback import (
    _FIELD_ANCHOR_SPECS,
    _locate_anchor_field_roi,
)


def _line(text: str, x: float, y: float, w: float, h: float, conf: float = 0.85):
    return SimpleNamespace(text=text, confidence=conf, bbox_processed=(x, y, w, h))


def _spec_map():
    return dict(_FIELD_ANCHOR_SPECS)


def test_dob_anchor_matches_ocr_corrupted_do8_and_d0b():
    dob_re = _spec_map()["dob"]
    assert dob_re.search("DOB")
    assert dob_re.search("D.O.B.")
    assert dob_re.search("DO8")
    assert dob_re.search("D0B")
    assert dob_re.search("D08")
    assert dob_re.search("Date of Birth:")
    assert not dob_re.search("DONOT")
    assert not dob_re.search("DOBSON")


def test_locate_dob_roi_with_do8_anchor_and_age_label():
    img = np.full((1000, 1656, 3), 255, dtype=np.uint8)
    # Draw synthetic dark ink inside the DOB comb region (x=865..1125, y=665..705)
    img[670:700, 880:1100] = 20
    lines = [
        _line("DO8", 807, 673, 48, 24, conf=0.64),
        _line("Age", 1146, 680, 35, 20, conf=0.72),
    ]
    roi = _locate_anchor_field_roi(img, lines, [], "dob", _spec_map()["dob"])
    assert roi is not None
    assert roi["anchor_text"] == "DO8"
    # Stops before the same-row "Age" label at x=1146
    assert roi["roi_bbox"]["x2"] <= 1146


def test_right_label_from_adjacent_lower_row_does_not_truncate_father_name():
    img = np.full((1000, 1656, 3), 255, dtype=np.uint8)
    # Draw synthetic handwriting strokes (not a solid black bar) spanning x=390..1130
    for sx in range(390, 1130, 22):
        img[550:578, sx:sx + 3] = 20
        img[562:565, sx:sx + 12] = 20
    lines = [
        _line("Father's/Mother's/", 73, 549, 158, 20, conf=0.85),
        _line("Husband's Name:", 72, 572, 165, 20, conf=0.84),
        # Tall OCR box from the row below ("Nationality: Indian") slightly touching y=584
        # whose vertical center (615.5) is far below the anchor center (570.5).
        _line("Nationality.non", 909, 584, 305, 63, conf=0.67),
    ]
    roi = _locate_anchor_field_roi(img, lines, [], "father_name", _spec_map()["father_name"])
    assert roi is not None
    # Must NOT truncate at x=905 because Nationality belongs to the row below.
    assert roi["roi_bbox"]["x2"] > 950
