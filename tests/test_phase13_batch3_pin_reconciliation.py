from types import SimpleNamespace

import cv2
import fitz
import numpy as np

from extraction.universal_extractor import _corroborate_stage3d_field_value
from handwriting.qwen_comb_fallback import locate_unresolved_field_comb_rois
from scripts.process_15_reserve_caf_pdfs import process_15_pdf


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def _run_process_15_pages(tmp_path, pages_lines):
    pdf_file = tmp_path / "dummy_pin.pdf"
    doc = fitz.open()
    for _ in pages_lines:
        doc.new_page(width=1200, height=1800)
    doc.save(str(pdf_file))
    doc.close()
    recs = [
        {"page_number": idx + 1, "lines": lns, "low_confidence_lines": []}
        for idx, lns in enumerate(pages_lines)
    ]
    return process_15_pdf(
        str(pdf_file),
        engine=None,
        stamp_detector=None,
        cache={},
        index=1,
        total=1,
        precomputed_page_records=recs,
    )


def test_present_vs_unrelated_page2_pin_preserves_page1_and_flags_conflict(tmp_path):
    p0 = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Complete Present/Local Address", 50, 500, 320, 520, 0.92),
        _line("PIN", 900, 660, 940, 680, 0.90),
        _line("500072", 960, 660, 1080, 680, 0.88),
    ]
    p1 = [
        _line("Government of India", 100, 100, 350, 120, 0.95),
        _line("Aadhaar", 100, 130, 200, 150, 0.95),
        _line("Warangal Telangana 506002", 100, 300, 420, 325, 0.92),
    ]
    res = _run_process_15_pages(tmp_path, [p0, p1])
    addr = res["address_details"]
    assert addr["pincode"] == "500072"
    assert addr["pin_source"] == "form_present_address"
    assert addr["pin_conflict"] is True
    pins_seen = {c["pin_code"] for c in addr["pin_candidates"]}
    assert pins_seen == {"500072", "506002"}


def test_present_address_pin_beats_permanent_address_pin(tmp_path):
    p0 = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Complete Present/Local Address", 50, 500, 320, 520, 0.92),
        _line("PIN: 500081", 800, 580, 950, 600, 0.90),
        _line("Permanent Address", 50, 700, 260, 720, 0.92),
        _line("PIN: 560078", 800, 780, 950, 800, 0.92),
    ]
    res = _run_process_15_pages(tmp_path, [p0])
    addr = res["address_details"]
    assert addr["pincode"] == "500081"
    assert addr["pin_source"] == "form_present_address"
    assert addr["pin_conflict"] is True


def test_page1_500084_vs_permanent_201058_preserves_provenance(tmp_path):
    p0 = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Complete Present/Local Address", 50, 500, 320, 520, 0.92),
        _line("PIN", 900, 580, 940, 600, 0.90),
        _line("500084", 960, 580, 1080, 600, 0.89),
        _line("Permanent Address", 50, 700, 260, 720, 0.92),
        _line("PIN: 201058", 800, 780, 950, 800, 0.92),
    ]
    res = _run_process_15_pages(tmp_path, [p0])
    addr = res["address_details"]
    assert addr["pincode"] == "500084"
    assert addr["pin_conflict"] is True
    assert any(c["source"] == "form_permanent_address" and c["pin_code"] == "201058" for c in addr["pin_candidates"])


def test_page1_533002_corroborated_by_page2_address(tmp_path):
    p0 = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Complete Present/Local Address", 50, 500, 320, 520, 0.92),
        _line("PIN: 533002", 800, 580, 950, 600, 0.91),
    ]
    p1 = [
        _line("Government of India", 100, 100, 350, 120, 0.95),
        _line("Kakinada Andhra Pradesh 533002", 100, 300, 460, 325, 0.93),
    ]
    res = _run_process_15_pages(tmp_path, [p0, p1])
    addr = res["address_details"]
    assert addr["pincode"] == "533002"
    assert addr["pin_conflict"] is False

    ok, val, src = _corroborate_stage3d_field_value("pincode", "533002", "Kakinada 533002")
    assert ok is True
    assert val == "533002"
    assert src == "page2_proof_pincode_match"


def test_fuzzy_p1n_anchor_matches_without_false_positives():
    img = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    cv2.putText(img, "505184", (920, 682), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
    cv2.rectangle(img, (910, 656), (1080, 688), (20, 20, 20), 2)

    lines = [
        _line("spine injury typing test", 50, 300, 300, 320, 0.92),
        _line("P1N:", 820, 660, 880, 680, 0.88),
        _line("505184", 910, 658, 1070, 686, 0.45),
    ]
    rois = locate_unresolved_field_comb_rois(
        page_img_bgr=img,
        page_lines=lines,
        low_conf_lines=[],
        unresolved_fields=["pincode"],
    )
    assert len(rois) == 1
    assert rois[0]["field_name"] == "pincode"
    assert rois[0]["anchor_text"] == "P1N:"
