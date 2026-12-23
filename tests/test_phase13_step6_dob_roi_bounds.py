from types import SimpleNamespace

import cv2
import numpy as np

from handwriting.qwen_comb_fallback import locate_unresolved_field_comb_rois


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def _blank_page_with_ink(w=1300, h=1800, ink_boxes=()):
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for (x1, y1, x2, y2) in ink_boxes:
        cv2.putText(img, "01 01 1983", (int(x1), int(y2 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    return img


def test_dob_roi_stops_before_age_and_ason_labels():
    img = _blank_page_with_ink(1300, 1800, [(686, 474, 926, 510), (1030, 479, 1180, 509)])
    lines = [
        _line("DOB:", 651, 480, 683, 495, 0.92),
        _line("01011970", 686, 474, 926, 510, 0.45),
        _line("Ason", 994, 480, 1031, 498, 0.7615),
        _line("01012013", 1030, 479, 1180, 509, 0.3687),
    ]
    rois = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
        unresolved_fields=["dob"],
    )
    assert len(rois) == 1
    assert rois[0]["field_name"] == "dob"
    assert rois[0]["roi_bbox"]["x2"] <= 990.0
    assert rois[0]["roi_bbox"]["x1"] >= 680.0


def test_dob_roi_preserves_left_digit_when_anchor_merges_inline_text():
    img = _blank_page_with_ink(1200, 1800, [(450, 381, 595, 405)])
    lines = [
        _line("6. Date of Birth: Lo1o", 292, 381, 501, 410, 0.85),
        _line("1983", 499, 381, 595, 401, 0.7084),
    ]
    rois = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
        unresolved_fields=["dob"],
    )
    assert len(rois) == 1
    assert rois[0]["field_name"] == "dob"
    assert rois[0]["roi_bbox"]["x1"] <= 460.0
    assert rois[0]["roi_bbox"]["x2"] >= 595.0
