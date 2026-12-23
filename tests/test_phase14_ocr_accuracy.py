from types import SimpleNamespace

from extraction.name_engine import UniversalCustomerNameEngine
from extraction.universal_extractor import _identify_unresolved_page1_fields


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def test_identify_unresolved_father_name_uses_page1_line_conf_and_mixed_case_garble():
    # 1. Low-conf single-token RapidOCR father name without field_evidence entry
    p1 = [
        _line("Father's Name:", 40, 450, 150, 470, 0.92),
        _line("Soesekay", 240, 450, 380, 470, 0.64),
    ]
    unresolved = _identify_unresolved_page1_fields(
        extracted_data={
            "father_or_husband_name": "Soesekay",
            "dob": "25/01/1990",
            "house_or_flat": "1-2-3",
            "pin_code": "500081",
            "aadhaar_number": "900000000008",
            "alternate_contact_no": "9876543210",
            "poi_doc_number": "900000000008",
            "sim_iccid": "89910000000000000007",
            "allocated_mobile_number": "9000000017",
        },
        field_evidence={},
        page1_lines=p1,
        page1_low_conf_lines=[],
        page2_text="",
    )
    assert "father_name" in unresolved

    # 2. Mixed-case merged OCR artifact ('KaRamlu') triggers father_name ROI
    p1_mix = [
        _line("Husband's Name:", 40, 450, 150, 470, 0.92),
        _line("KaRamlu", 240, 450, 380, 470, 0.78),
    ]
    unresolved_mix = _identify_unresolved_page1_fields(
        extracted_data={
            "father_or_husband_name": "KaRamlu",
            "dob": "01/01/1961",
            "house_or_flat": "1-2-3",
            "pin_code": "534432",
            "aadhaar_number": "900000000008",
            "alternate_contact_no": "9876543210",
            "poi_doc_number": "900000000008",
            "sim_iccid": "89910000000000000008",
            "allocated_mobile_number": "9000000018",
        },
        field_evidence={},
        page1_lines=p1_mix,
        page1_low_conf_lines=[],
        page2_text="",
    )
    assert "father_name" in unresolved_mix


def test_multitoken_htr_qwen_roi_outranks_subthreshold_single_token_rapidocr():
    engine = UniversalCustomerNameEngine()
    page_records = [
        {
            "page_number": 1,
            "width": 1200,
            "height": 1800,
            "lines": [
                _line("Customer's Name'", 42, 399, 159, 416, 0.91),
                _line("CeTANA", 242, 398, 439, 425, 0.6916),
            ],
            "low_confidence_lines": [],
        }
    ]
    parser_cands = [
        {
            "value": "CheTana C.",
            "ocr_confidence": 0.74,
            "association_confidence": 0.86,
            "source_role": "labeled_kv",
            "document_source": "form",
            "page_number": 1,
            "bounding_box": {"x1": 165.0, "y1": 394.0, "x2": 805.0, "y2": 420.0},
            "field_label": "Customer's Name'",
            "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
        }
    ]
    res = engine.extract_and_validate(
        page_records=page_records,
        doc_type="airtel_caf",
        parser_candidates=parser_cands,
    )
    assert res.normalized_value == "CheTana C."
