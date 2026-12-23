"""Stage 2C: Candidate Arbitration, Provenance & Contextual Filtering Tests."""

import fitz
import pytest

from app.models.document import BoundingBox, OCRLine
from extraction.name_engine import (
    TEMPLATE_NOISE_EXACT,
    NameCandidate,
    NameSourceProvenance,
    NameValidationStatus,
    UniversalCustomerNameEngine,
    preserve_and_clean_name,
)
from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
from extraction.universal_extractor import UniversalDocumentExtractor


def _line(text: str, conf: float, x1: float, y1: float, x2: float, y2: float, page: int = 1) -> OCRLine:
    return OCRLine(
        text=text,
        confidence=conf,
        page=page,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_safeguard1_no_global_rejection_of_ocr_corrupted_strings():
    """Safeguard #1: OCR-corrupted words like Gendent/Gende/praduced must not be globally blacklisted."""
    for token in ("gendent", "gende", "gendre", "praduced", "code"):
        assert token not in TEMPLATE_NOISE_EXACT

    cleaned, _ = preserve_and_clean_name("Gendent Kumar")
    assert cleaned == "Gendent Kumar"

    engine = UniversalCustomerNameEngine()
    res = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    _line("Name", 0.94, 40, 100, 120, 120),
                    _line("Gendent Kumar", 0.91, 140, 100, 320, 120),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="identity_card",
    )
    assert res.original_value == "Gendent Kumar"


def test_contextual_name58_local_reference_and_qwen_ranking():
    """Name/58 under LOCAL REFERENCE must enter non-customer context; R. RAVI beats DOCUMENTS SUBMITTED and am."""
    engine = UniversalCustomerNameEngine()
    p1_lines = [
        _line("Customer Application Form", 0.96, 40, 20, 350, 45),
        _line("Customer Name", 0.95, 40, 220, 190, 240),
        _line("am", 0.354, 210, 220, 260, 240),
        _line("LOCAL REFERENCE", 0.95, 40, 600, 220, 620),
        _line("Name/58", 0.91, 40, 650, 130, 670),
        _line("DOCUMENTS SUBMITTED", 0.9227, 40, 680, 280, 700),
    ]
    p2_lines = [
        _line("UNIQUE IDENTIFICATION AUTHORITY OF INDIA", 0.96, 40, 30, 500, 55, page=2),
        _line("R. RAVI", 0.93, 180, 180, 280, 205, page=2),
        _line("DOB: 01/05/1980", 0.92, 180, 220, 320, 240, page=2),
    ]
    parser_candidates = [
        {
            "value": "R. RAVI",
            "page_number": 1,
            "bounding_box": {"x1": 210, "y1": 215, "x2": 360, "y2": 245},
            "label_bounding_box": {"x1": 40, "y1": 220, "x2": 190, "y2": 240},
            "ocr_confidence": 0.74,
            "association_confidence": 0.86,
            "field_label": "Customer Name",
            "source_role": "labeled_kv",
            "document_source": "form",
            "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
            "ocr_text": "R. RAVI",
            "confidence_provenance": {
                "raw_ocr_confidence": None,
                "configured_fallback_confidence": 0.74,
                "association_confidence": 0.86,
                "evidence_source": "htr_qwen_roi_fallback",
                "original_row_ocr": "am",
            },
        }
    ]
    res = engine.extract_and_validate(
        page_records=[
            {"page_number": 1, "lines": p1_lines, "low_confidence_lines": []},
            {"page_number": 2, "lines": p2_lines, "low_confidence_lines": []},
        ],
        doc_type="airtel_caf",
        parser_candidates=parser_candidates,
    )
    assert res.original_value == "R. RAVI"
    # Safeguard #4: VLM fallback cannot auto-promote to VERIFIED
    assert res.validation_status == NameValidationStatus.NEEDS_REVIEW
    selected_cand = next(
        c for c in res.candidates
        if c.original_value == "R. RAVI" and "htr_qwen_roi" in c.source.extraction_method
    )
    assert "UNVERIFIED_VLM_FALLBACK_CONFIDENCE" in selected_cand.rejection_reasons
    assert selected_cand.confidence_provenance["raw_ocr_confidence"] is None
    assert selected_cand.confidence_provenance["configured_fallback_confidence"] == 0.74
    assert all(c.original_value != "DOCUMENTS SUBMITTED" for c in res.candidates)


def test_glued_distributor_declaration_lookback_and_pos_footer_rejection():
    """DISTRIBUTORDECLARATION 13 lines above Name + Stamp/Code footer must be rejected with provenance."""
    engine = UniversalCustomerNameEngine()
    p1_lines = [
        _line("Customer Application Form", 0.96, 40, 20, 350, 45),
        _line("Customer Name", 0.95, 40, 220, 190, 240),
        _line("RAJESH KUMAR", 0.94, 210, 220, 390, 242),
        _line("DISTRIBUTORDECLARATION", 0.91, 40, 2180, 320, 2202),
    ]
    for idx in range(12):
        y = 2205 + idx * 10
        p1_lines.append(_line(f"Field line {idx}", 0.90, 40, y, 220, y + 8))
    p1_lines.extend([
        _line("Stamp", 0.90, 300, 2334, 370, 2348),
        _line("Name", 0.92, 40, 2334, 100, 2348),
        _line("Code.", 0.7433, 500, 2334, 560, 2348),
        _line("BANJARAHIULSHYDFSABAO", 0.7613, 40, 2354, 290, 2374),
        _line("Code.", 0.7433, 40, 2380, 100, 2398),
    ])
    p2_lines = [
        _line("UNIQUE IDENTIFICATION AUTHORITY OF INDIA", 0.96, 40, 30, 500, 55, page=2),
        _line("RAJESH KUMAR", 0.94, 180, 180, 360, 205, page=2),
        _line("DOB: 01/05/1985", 0.93, 180, 220, 320, 240, page=2),
    ]
    res = engine.extract_and_validate(
        page_records=[
            {"page_number": 1, "lines": p1_lines, "low_confidence_lines": []},
            {"page_number": 2, "lines": p2_lines, "low_confidence_lines": []},
        ],
        doc_type="airtel_caf",
    )
    assert res.original_value == "RAJESH KUMAR"
    assert res.validation_status == NameValidationStatus.VERIFIED
    rej_texts = {c.original_value: c.rejection_reasons for c in res.rejected_candidates}
    assert "BANJARAHIULSHYDFSABAO" in rej_texts
    assert "non_customer_section_context" in rej_texts["BANJARAHIULSHYDFSABAO"]


def test_page1_caf_suppresses_statutory_aadhaar_layout_noise():
    """Multi-page CAF Page 1 containing UIDAI/DOB keywords must not emit aadhaar_statutory_layout noise."""
    engine = UniversalCustomerNameEngine()
    p1_lines = [
        _line("Airtel Customer Application Form", 0.96, 40, 20, 420, 45),
        _line("Customer Name", 0.95, 40, 160, 190, 180),
        _line("Venkatesh Rao Malladi", 0.93, 210, 160, 480, 182),
        _line("Government of India", 0.72, 40, 900, 240, 920),
        _line("Gendent", 0.6707, 40, 930, 140, 950),
        _line("DOB 01/07/1958", 0.85, 40, 960, 200, 980),
        _line("UIDAI consent", 0.88, 40, 990, 210, 1010),
    ]
    p2_lines = [
        _line("Government of India", 0.95, 40, 30, 250, 55, page=2),
        _line("Malladi Venkatesh Rao", 0.8845, 160, 180, 460, 205, page=2),
        _line("DOB: 01/07/1958", 0.91, 160, 220, 320, 240, page=2),
    ]
    res = engine.extract_and_validate(
        page_records=[
            {"page_number": 1, "lines": p1_lines, "low_confidence_lines": []},
            {"page_number": 2, "lines": p2_lines, "low_confidence_lines": []},
        ],
        doc_type="airtel_caf",
    )
    assert res.original_value == "Venkatesh Rao Malladi"
    assert res.validation_status == NameValidationStatus.VERIFIED
    all_vals = {c.original_value for c in res.candidates + res.rejected_candidates}
    assert "Gendent" not in all_vals


def test_spatial_kv_blocks_declarant_checklist_and_preserves_ocr_confidence():
    """Spatial KV engine blocks declarant/praduced name associations and emits real OCR confidence in evidence."""
    kv_engine = SpatialKeyValueAssociationEngine()
    lines = [
        _line("Customer Name", 0.95, 40, 100, 180, 120),
        _line("Ramesh Babu", 0.9123, 210, 100, 360, 120),
        _line("t.Full Name & Address of the Declarant", 0.89, 40, 500, 360, 520),
        _line("praduced in support.Yes/No", 0.88, 40, 535, 310, 555),
        _line("6. DOCUMENTS SUBMITTED", 0.92, 40, 600, 290, 620),
    ]
    assocs = kv_engine.extract_associations(lines=lines, page_width=1000, page_height=1400)
    for field_key in ("full_name", "applicant_name", "customer_name", "address"):
        if field_key in assocs:
            assert "praduced" not in assocs[field_key].value_text.lower()
            assert "documents submitted" not in assocs[field_key].value_text.lower()

    name_assoc = assocs.get("applicant_name") or assocs.get("customer_name") or assocs.get("full_name")
    assert name_assoc is not None
    assert name_assoc.value_text == "Ramesh Babu"
    assert name_assoc.evidence["ocr_confidence"] == pytest.approx(0.9123, abs=1e-4)

    # Verify NameEngine consumes evidence["ocr_confidence"] instead of synthetic fallback
    ne = UniversalCustomerNameEngine()
    assoc_dict = name_assoc.model_dump() if hasattr(name_assoc, "model_dump") else name_assoc.dict()
    assoc_dict["page_number"] = 1
    name_res = ne.extract_and_validate(
        page_records=[{"page_number": 1, "lines": [_line("Ramesh Babu", 0.9123, 210, 100, 360, 120)], "low_confidence_lines": []}],
        doc_type="identity_card",
        spatial_associations={"applicant_name": assoc_dict},
    )
    assert name_res.original_value == "Ramesh Babu"
    assert name_res.ocr_confidence == pytest.approx(0.9123, abs=1e-4)


def test_multitier_rank_key_prefers_tier2_qwen_over_weak_assoc_and_low_ocr():
    """Direct _candidate_rank_key ordering: Tier 3 > Tier 2 (Qwen fallback) > Tier 1 (weak assoc) > Tier 0 (low OCR)."""
    def _mk(val: str, ocr: float, assoc: float, reasons: list, role: str = "labeled_kv", method: str = "ocr_kv"):
        return NameCandidate(
            original_value=val,
            normalized_value=val,
            ocr_confidence=ocr,
            association_confidence=assoc,
            source_role=role,
            document_source="form",
            source=NameSourceProvenance(
                page_number=1,
                ocr_text=val,
                extraction_method=method,
                ocr_confidence=ocr,
            ),
            rejection_reasons=reasons,
        )

    c_clean = _mk("RAMESH KUMAR", 0.93, 0.90, [])
    c_qwen = _mk("R. RAVI", 0.74, 0.86, ["UNCERTAIN_OCR_CONFIDENCE", "UNVERIFIED_VLM_FALLBACK_CONFIDENCE"], method="htr_qwen_roi")
    c_weak_assoc = _mk("SOME PHRASE", 0.92, 0.50, [], role="primary_form")
    c_low_ocr = _mk("am", 0.354, 0.88, ["LOW_OCR_CONFIDENCE"])

    ranked = sorted(
        [c_low_ocr, c_weak_assoc, c_qwen, c_clean],
        key=UniversalCustomerNameEngine._candidate_rank_key,
        reverse=True,
    )
    assert [c.original_value for c in ranked] == [
        "RAMESH KUMAR",
        "R. RAVI",
        "SOME PHRASE",
        "am",
    ]


def test_universal_extractor_mismatch_syncs_stale_parser_value_with_provenance(monkeypatch):
    """Safeguard #3: UniversalDocumentExtractor must overwrite stale customer_name on MISMATCH and retain provenance."""
    extractor = UniversalDocumentExtractor()
    monkeypatch.setattr(extractor.htr_engine, "analyze_page_handwriting", lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}})
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    doc = fitz.open()
    p1 = doc.new_page(width=600, height=800)
    p1.insert_text((50, 40), "BHARTI AIRTEL LIMITED\nAIRTEL CUSTOMER APPLICATION FORM", fontsize=12)
    p1.insert_text((50, 100), "Customer Name: SURESH BABU", fontsize=12)
    p1.insert_text((50, 140), "Mobile Number: 9840123456", fontsize=12)
    p2 = doc.new_page(width=600, height=800)
    p2.insert_text((50, 40), "GOVERNMENT OF INDIA", fontsize=12)
    p2.insert_text((50, 70), "UNIQUE IDENTIFICATION AUTHORITY OF INDIA", fontsize=12)
    p2.insert_text((50, 120), "MAHESH REDDY", fontsize=12)
    p2.insert_text((50, 150), "DOB: 01/01/1980", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    # Simulate stale/corrupted parser value before Step 6.7 arbitration via name_engine wrapper check
    orig_extract_caf = extractor._extract_telecom_caf_fields

    def _inject_stale_parser(*args, **kwargs):
        data = orig_extract_caf(*args, **kwargs)
        data["customer_name"] = "STALE PARSER JUNK"
        data["applicant_name"] = "STALE PARSER JUNK"
        data["subscriber_name"] = "STALE PARSER JUNK"
        data["full_name"] = "STALE PARSER JUNK"
        return data

    # Also ensure extract_and_validate sees clean Page 1 SURESH BABU vs Page 2 MAHESH REDDY even if spatial KV merged earlier
    monkeypatch.setattr(extractor, "_extract_telecom_caf_fields", _inject_stale_parser)

    res = extractor.process(pdf_bytes, filename="synthetic_mismatch_caf.pdf")
    ed = res["extracted_data"]
    cn_val = ed["customer_name_validation"]

    assert cn_val["validation_status"] == "MISMATCH"
    assert ed["customer_name"] == cn_val["original_value"]
    assert ed["customer_name"] != "STALE PARSER JUNK"
    assert ed["applicant_name"] == ed["customer_name"]
    assert ed["subscriber_name"] == ed["customer_name"]
    assert ed["full_name"] == ed["customer_name"]
    assert isinstance(cn_val.get("conflicting_candidates"), list)
    assert "previous_parser_value" in cn_val
    assert "previous_parser_value" in res["field_evidence"]["customer_name"]
    assert res["status"] == "needs_review"
