from types import SimpleNamespace

import cv2
import numpy as np

from handwriting.qwen_comb_fallback import (
    _find_dob_age_split_x,
    _find_first_dob_comb_border_x,
    locate_unresolved_field_comb_rois,
)


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def test_merged_dob_anchor_detects_first_comb_border_and_preserves_first_cell():
    img = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    # Printed label 'Date of Birth:' from x=292..382, whitespace 383..390, then 6 comb cells 391..612
    cv2.putText(img, "6.Date of Birth:", (294, 402), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)
    for bx in (391, 428, 465, 502, 539, 575, 612):
        cv2.line(img, (bx, 381), (bx, 410), (30, 30, 30), 2)
    cv2.line(img, (391, 381), (612, 381), (30, 30, 30), 1)
    cv2.line(img, (391, 410), (612, 410), (30, 30, 30), 1)
    cv2.putText(img, "0 1 0 9 8 3", (398, 402), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)

    bx = _find_first_dob_comb_border_x(img, 292, 381, 501, 410)
    assert bx is not None
    assert 385 <= bx <= 391

    lines = [
        _line("6. Date of Birth: Lo1o", 292, 381, 501, 410, 0.85),
        _line("1983", 499, 381, 595, 401, 0.7084),
    ]
    rois = locate_unresolved_field_comb_rois(img, lines, [], unresolved_fields=["dob"])
    assert len(rois) == 1
    assert rois[0]["roi_bbox"]["x1"] <= 391.0
    assert rois[0]["roi_bbox"]["x2"] >= 595.0


def test_dob_age_cluster_separation_when_age_label_missed():
    img = np.full((1800, 1300, 3), 255, dtype=np.uint8)
    # 8-cell DOB comb 686..881 (24px step), then 46px gap, then Age comb 927..982
    dob_xs = [686, 711, 736, 761, 785, 809, 833, 857, 881]
    for bx in dob_xs:
        cv2.line(img, (bx, 472), (bx, 510), (30, 30, 30), 2)
    cv2.putText(img, "01011970", (690, 502), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)

    age_xs = [927, 955, 982]
    for bx in age_xs:
        cv2.line(img, (bx, 472), (bx, 510), (30, 30, 30), 2)
    cv2.putText(img, "43", (933, 502), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)

    split_x2 = _find_dob_age_split_x(img, 684, 460, 990, 514)
    assert split_x2 is not None
    assert 881 <= split_x2 <= 890

    lines = [
        _line("DOB:", 651, 480, 683, 495, 0.92),
        _line("Ason", 994, 480, 1031, 498, 0.7615),
    ]
    rois = locate_unresolved_field_comb_rois(img, lines, [], unresolved_fields=["dob"])
    assert len(rois) == 1
    assert rois[0]["roi_bbox"]["x2"] <= 895.0


def test_ambiguous_gap_does_not_split_and_no_border_falls_back_safely():
    img = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    # Uniformly spaced 8 cells (30px step, no wide inter-comb gap)
    for idx in range(9):
        bx = 400 + idx * 30
        cv2.line(img, (bx, 472), (bx, 510), (30, 30, 30), 2)
    assert _find_dob_age_split_x(img, 396, 465, 650, 515) is None

    # No vertical borders in anchor box -> _find_first_dob_comb_border_x returns None cleanly
    blank = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    assert _find_first_dob_comb_border_x(blank, 292, 381, 501, 410) is None
