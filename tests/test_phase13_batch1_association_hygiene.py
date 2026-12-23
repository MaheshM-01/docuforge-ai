import fitz
from types import SimpleNamespace

from extraction.name_engine import UniversalCustomerNameEngine
from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
from scripts.process_15_reserve_caf_pdfs import process_15_pdf


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox=[x1, y1, x2, y2], confidence=conf)


def test_subscriber_declaration_and_status_profession_never_become_customer_name():
    kv = SpatialKeyValueAssociationEngine()
    # 1. Declaration below "subscriber to Bharti Airtel Ltd"
    lines_decl = [
        _line("subscriber to Bharti Airtel Ltd", 346, 2203, 786, 2255, 0.91),
        _line("IWe have settles all dues against this connection and would like to", 351, 2269, 1418, 2344, 0.89),
    ]
    assoc_decl = kv.extract_associations(lines_decl, page_number=3, page_width=1600, page_height=2600)
    assert "subscriber_name" not in assoc_decl

    # 2. Inline declaration containing "subscriber"
    lines_inline = [
        _line("subscriber in my presence Thave matched thephotograph attached on CAP with the", 40, 1239, 494, 1258, 0.8883),
    ]
    assoc_inline = kv.extract_associations(lines_inline, page_number=1, page_width=1200, page_height=1800)
    assert "subscriber_name" not in assoc_inline

    # 3. Status of Subscriber -> Individual / Individuat
    lines_status = [
        _line("Status of Subscriber!", 91, 218, 218, 235, 0.90),
        _line("Individuat", 248, 221, 308, 238, 0.7684),
    ]
    assoc_status = kv.extract_associations(lines_status, page_number=1, page_width=1200, page_height=1800)
    assert "subscriber_name" not in assoc_status

    # 4. 19.Profession of Subscriber -> Self-Employed
    lines_prof = [
        _line("19.Profession of Subscriber:", 41, 783, 199, 800, 0.90),
        _line("Self-Employed", 241, 783, 328, 800, 0.8834),
    ]
    assoc_prof = kv.extract_associations(lines_prof, page_number=1, page_width=1200, page_height=1800)
    assert "subscriber_name" not in assoc_prof


def test_legitimate_subscriber_name_still_extracts():
    kv = SpatialKeyValueAssociationEngine()
    lines = [
        _line("Subscriber Name:", 50, 300, 190, 320, 0.95),
        _line("Ramesh Kumar", 210, 300, 360, 320, 0.93),
    ]
    assoc = kv.extract_associations(lines, page_number=1, page_width=1200, page_height=1800)
    assert "subscriber_name" in assoc
    assert assoc["subscriber_name"].value_text == "Ramesh Kumar"

    lines_short = [
        _line("Subscriber:", 50, 300, 150, 320, 0.95),
        _line("Lakshmi Devi", 210, 300, 360, 320, 0.92),
    ]
    assoc_short = kv.extract_associations(lines_short, page_number=1, page_width=1200, page_height=1800)
    assert "subscriber_name" in assoc_short
    assert assoc_short["subscriber_name"].value_text == "Lakshmi Devi"


def test_short_ocr_fragment_does_not_outrank_supported_qwen_name():
    engine = UniversalCustomerNameEngine()
    page_records = [
        {
            "page_number": 1,
            "width": 1200,
            "height": 1800,
            "lines": [
                _line("Customer's Name'", 37, 396, 154, 412, 0.91),
                _line("US", 303, 393, 352, 414, 0.6195),
            ],
            "low_confidence_lines": [],
        },
        {
            "page_number": 2,
            "width": 1200,
            "height": 1800,
            "lines": [
                _line("Government of India", 200, 100, 500, 125, 0.95),
                _line("KARAN MEHTA", 541, 499, 631, 523, 0.8928),
                _line("S/O: Paisa Jagadeeshwar", 541, 530, 760, 552, 0.88),
            ],
            "low_confidence_lines": [],
        },
    ]
    parser_cands = [
        {
            "value": "KARAN MEHTA",
            "ocr_confidence": 0.74,
            "association_confidence": 0.86,
            "source_role": "labeled_kv",
            "document_source": "form",
            "page_number": 1,
            "bounding_box": {"x1": 199.0, "y1": 389.0, "x2": 764.0, "y2": 417.0},
            "field_label": "Customer's Name'",
            "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
        }
    ]
    res = engine.extract_and_validate(
        page_records=page_records,
        doc_type="airtel_caf",
        parser_candidates=parser_cands,
    )
    assert res.normalized_value == "KARAN MEHTA"


def test_legitimate_short_name_and_initials_preserved():
    engine = UniversalCustomerNameEngine()
    page_records = [
        {
            "page_number": 1,
            "width": 1200,
            "height": 1800,
            "lines": [
                _line("Customer's Name:", 37, 396, 154, 412, 0.91),
                _line("Om", 200, 393, 250, 414, 0.78),
            ],
            "low_confidence_lines": [],
        }
    ]
    res = engine.extract_and_validate(page_records=page_records, doc_type="airtel_caf")
    assert res.normalized_value == "Om"


def _run_process_15_with_lines(tmp_path, lines):
    pdf_file = tmp_path / "dummy.pdf"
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
        precomputed_page_records=[{"page_number": 1, "lines": lines, "low_confidence_lines": []}],
    )
    return res.get("subscriber_details", {})


def test_father_husband_rejects_hubsand_and_declaration_phrases(tmp_path):
    p0 = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Customer's Name: G. ARUN KUMAR", 50, 200, 350, 220, 0.92),
        _line("Father's / Husband's Name:", 50, 250, 220, 270, 0.90),
        _line("Hubsand", 240, 250, 330, 270, 0.85),
    ]
    out1 = _run_process_15_with_lines(tmp_path, p0)
    assert out1.get("father_or_husband_name") != "Hubsand"

    p0_decl = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Customer's Name: ROHIT SHARMA", 50, 200, 350, 220, 0.92),
        _line("Father's / Husband's Name:", 50, 250, 220, 270, 0.90),
        _line("the needful and oblige", 240, 250, 450, 270, 0.88),
    ]
    out2 = _run_process_15_with_lines(tmp_path, p0_decl)
    assert out2.get("father_or_husband_name") != "the needful and oblige"

    p0_valid = [
        _line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95),
        _line("Customer's Name: ROHIT SHARMA", 50, 200, 350, 220, 0.92),
        _line("Father's / Husband's Name:", 50, 250, 220, 270, 0.90),
        _line("SUNIL KUMAR GUPTA", 240, 250, 450, 270, 0.91),
    ]
    out3 = _run_process_15_with_lines(tmp_path, p0_valid)
    assert out3.get("father_or_husband_name") == "SUNIL KUMAR GUPTA"
