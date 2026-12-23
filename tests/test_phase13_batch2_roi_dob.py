from types import SimpleNamespace

import cv2
import fitz
import numpy as np

from extraction.universal_extractor import (
    _corroborate_stage3d_field_value,
    _identify_unresolved_page1_fields,
)
from handwriting.qwen_comb_fallback import (
    locate_unresolved_customer_name_comb_roi,
    locate_unresolved_field_comb_rois,
)
from scripts.process_15_reserve_caf_pdfs import process_15_pdf


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def _blank_page_with_ink(w=1200, h=1800, ink_boxes=()):
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for (x1, y1, x2, y2) in ink_boxes:
        cv2.putText(img, "SAMPLE 9000000015", (int(x1), int(y2 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    return img


def test_imsi_does_not_truncate_sim_iccid_roi():
    img = _blank_page_with_ink(1200, 1800, [(200, 336, 840, 366)])
    lines = [
        _line("SIM No.", 43, 342, 110, 359, 0.92),
        _line("IMSI", 521, 308, 548, 322, 0.92),
        _line("9000000015", 200, 336, 480, 366, 0.72),
        _line("000278920U", 505, 336, 840, 366, 0.65),
    ]
    rois = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
        unresolved_fields=["sim_iccid"],
    )
    assert len(rois) == 1
    assert rois[0]["field_name"] == "sim_iccid"
    assert rois[0]["roi_bbox"]["x2"] >= 800.0


def test_tata_docomo_serial_no_sim_iccid_requires_sim_context(tmp_path):
    # 1. With TATA DOCOMO context -> ROI locates Serial No.
    img = _blank_page_with_ink(1200, 1800, [(260, 280, 740, 310)])
    lines_tata = [
        _line("TATA DOCOMO Prepaid CAF", 50, 80, 400, 110, 0.95),
        _line("Serial No.", 50, 280, 160, 305, 0.92),
        _line("89910000000000000006", 260, 280, 740, 310, 0.68),
    ]
    rois_tata = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines_tata,
        low_conf_lines=[],
        unresolved_fields=["sim_iccid"],
    )
    assert len(rois_tata) == 1
    assert rois_tata[0]["anchor_text"] == "Serial No."

    # 2. Without SIM/TATA context -> Serial No. must NOT match sim_iccid
    lines_non_sim = [
        _line("Invoice Form", 50, 80, 300, 110, 0.95),
        _line("Serial No.", 50, 280, 160, 305, 0.92),
        _line("1234567890", 260, 280, 500, 310, 0.85),
    ]
    rois_non_sim = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines_non_sim,
        low_conf_lines=[],
        unresolved_fields=["sim_iccid"],
    )
    assert rois_non_sim == []

    # 3. process_15_pdf extracts Serial No. on TATA DOCOMO
    pdf_file = tmp_path / "tata.pdf"
    doc = fitz.open()
    doc.new_page(width=1200, height=1800)
    doc.save(str(pdf_file))
    doc.close()
    res = process_15_pdf(
        str(pdf_file),
        engine=None,
        stamp_detector=None,
        cache={},
        index=1,
        total=1,
        precomputed_page_records=[{"page_number": 1, "lines": lines_tata, "low_confidence_lines": []}],
    )
    assert res["telecom_identifiers"]["sim_iccid"] == "89910000000000000006"


def test_distributor_local_ref_name_not_customer_name_roi():
    img = _blank_page_with_ink(1200, 1800, [(670, 1416, 980, 1442)])
    lines = [
        _line("Local Reference (for outstation customers)", 40, 1370, 500, 1390, 0.92),
        _line("Name", 627, 1424, 662, 1438, 0.90),
        _line("Calling Party No.", 800, 1424, 950, 1438, 0.90),
    ]
    roi = locate_unresolved_customer_name_comb_roi(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
    )
    assert roi is None


def test_personal_details_header_excluded_from_customer_name_crop():
    img = _blank_page_with_ink(1200, 1800, [(240, 396, 700, 424), (500, 363, 780, 387)])
    lines = [
        _line("PERSONAL DETAILS", 500, 363, 780, 387, 0.92),
        _line("Customer's Name", 62, 384, 177, 400, 0.90),
        _line("SOEKHA BANDHAWKD", 243, 396, 714, 423, 0.66),
    ]
    roi = locate_unresolved_customer_name_comb_roi(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
    )
    assert roi is not None
    assert roi["roi_bbox"]["y1"] >= 387.0
    assert roi["roi_bbox"]["y2"] >= 420.0


def test_dob_multiline_and_yob_rejection():
    ok, val, src = _corroborate_stage3d_field_value("dob", "16081985\n1391", "")
    assert val == "16/08/1985"
    assert not ok
    assert src is None

    ok_yob_alone, val_yob_alone, src_yob_alone = _corroborate_stage3d_field_value("dob", "1993", "")
    assert not ok_yob_alone
    assert val_yob_alone is None
    assert src_yob_alone is None

    ok_yob_p2, val_yob_p2, src_yob_p2 = _corroborate_stage3d_field_value("dob", "1993", "Year of Birth 1993")
    assert not ok_yob_p2
    assert val_yob_p2 == "1993"
    assert src_yob_p2 == "page2_proof_yob_partial"

    unresolved = _identify_unresolved_page1_fields(
        extracted_data={"dob": "1993", "father_or_husband_name": "Ramesh Kumar", "house_or_flat": "1-2-3", "pin_code": "500001", "aadhaar_number": "123456789012", "alternate_contact_no": "9876543210", "poi_doc_number": "123456789012", "sim_iccid": "89910000000000000007", "allocated_mobile_number": "9000000016"},
        field_evidence={},
        page1_lines=[],
        page1_low_conf_lines=[],
        page2_text="",
    )
    assert "dob" in unresolved
