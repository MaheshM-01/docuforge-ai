from types import SimpleNamespace

import fitz

from scripts.process_15_reserve_caf_pdfs import process_15_pdf


def _line(text, x1, y1, x2, y2, conf=0.90):
    return SimpleNamespace(text=text, bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2}, confidence=conf)


def _run_pages(tmp_path, pages_lines):
    pdf_file = tmp_path / "dummy_rel.pdf"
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


def test_ordinary_do_the_needful_and_so_sentences_do_not_become_relative_name(tmp_path):
    p0 = [_line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95)]
    p1 = [
        _line("Government of India", 100, 100, 350, 120, 0.95),
        _line("Kindly do the needful and oblige", 100, 300, 520, 325, 0.91),
        _line("Please process so this request is completed", 100, 340, 560, 365, 0.90),
    ]
    res = _run_pages(tmp_path, [p0, p1])
    assert res["subscriber_details"]["father_or_husband_name"] in (None, "NOT_EXTRACTED")


def test_valid_so_do_wo_co_relationship_markers_still_extract(tmp_path):
    p0 = [_line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95)]
    for marker_line, expected in [
        ("S/O: Ramesh Kumar", "Ramesh Kumar"),
        ("D/O Sita Devi", "Sita Devi"),
        ("W/O. Raju Rao", "Raju Rao"),
        ("C/O Mohan Lal", "Mohan Lal"),
        ("SO: Suresh Babu", "Suresh Babu"),
    ]:
        p1 = [
            _line("Government of India", 100, 100, 350, 120, 0.95),
            _line(marker_line, 100, 300, 420, 325, 0.92),
        ]
        res = _run_pages(tmp_path, [p0, p1])
        assert res["subscriber_details"]["father_or_husband_name"] == expected


def test_declaration_boilerplate_rejection_remains_effective(tmp_path):
    p0 = [_line("Bharti Airtel Limited", 50, 50, 300, 70, 0.95)]
    p1 = [
        _line("Government of India", 100, 100, 350, 120, 0.95),
        _line("S/O: hereby undertake all dues", 100, 300, 480, 325, 0.90),
    ]
    res = _run_pages(tmp_path, [p0, p1])
    assert res["subscriber_details"]["father_or_husband_name"] in (None, "NOT_EXTRACTED")
