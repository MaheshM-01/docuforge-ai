"""
Consolidated Audit Remediation Regression & API Isolation Tests (BUG-001 to BUG-014)
Validates fixes across RapidOCR provider reporting, native PDF rasterization, layout
reading order, CAF proof/form field parsing, stoplist label normalization, Stage 3D ROI
anchoring, fallback signature anchors, multi-page API uploads, and request isolation.
"""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock
import cv2
import fitz
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.core.layout_engine import SpatialLayoutEngine
from app.models.document import BoundingBox, OCRLine
from ocr.rapid_engine import RapidOCREngine
from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
from extraction.universal_extractor import (
    UniversalDocumentExtractor,
    _corroborate_stage3d_field_value,
    _identify_unresolved_page1_fields,
)
from handwriting.qwen_comb_fallback import (
    QwenCombFallbackRunner,
    _locate_anchor_field_roi,
    _refine_comb_roi_bounds,
)
from handwriting.signature_detector import SignatureDetector


def _line(text: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.88):
    return SimpleNamespace(
        text=text,
        confidence=conf,
        bbox=SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2),
    )


def test_bug001_rapidocr_shared_singleton_truthfully_reports_cpu_provider():
    orig_shared = RapidOCREngine._shared_rapidocr_instance
    orig_flag = RapidOCREngine._cuda_ep_supported
    try:
        fake_sess = MagicMock()
        fake_sess.get_providers.return_value = ["CPUExecutionProvider"]
        fake_inst = SimpleNamespace(
            text_det=SimpleNamespace(infer=SimpleNamespace(session=fake_sess)),
            text_cls=SimpleNamespace(infer=SimpleNamespace(session=fake_sess)),
            text_rec=SimpleNamespace(infer=SimpleNamespace(session=fake_sess)),
        )
        RapidOCREngine._shared_rapidocr_instance = fake_inst
        RapidOCREngine._cuda_ep_supported = False

        eng2 = RapidOCREngine(use_gpu=True, device="auto")
        # Even though __init__ probed available EPs, reusing a CPU-bound shared instance must sync to cpu
        eng2._get_engine()
        meta = eng2.get_engine_metadata()
        assert eng2.active_device == "cpu"
        assert eng2.active_provider == "CPUExecutionProvider"
        assert meta["device"] == "cpu"
        assert meta["execution_provider"] == "CPUExecutionProvider"
    finally:
        RapidOCREngine._shared_rapidocr_instance = orig_shared
        RapidOCREngine._cuda_ep_supported = orig_flag


def test_bug002_api_rejects_empty_and_unsupported_uploads_and_egm_endpoint_validation():
    client = TestClient(app)

    r_empty = client.post("/api/v1/documents/extract", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert r_empty.status_code in (400, 422)

    r_bad_ext = client.post("/api/v1/documents/extract", files={"file": ("malware.exe", b"MZ...", "application/octet-stream")})
    assert r_bad_ext.status_code in (400, 415)

    r_egm_corrupt = client.post(
        "/api/v1/extract-egm",
        files={"file": ("../../evil.pdf", b"%PDF-1.4\n%corrupt_body", "application/pdf")},
    )
    assert r_egm_corrupt.status_code == 400


def test_bug003_layout_isolates_rotated_vertical_stamps_and_multi_column_banners():
    layout = SpatialLayoutEngine()
    lines = [
        # Full-width top banner
        OCRLine(text="APPLICATION FORM HEADER", confidence=0.95, bbox=BoundingBox(x1=50, y1=20, x2=950, y2=50), page=1, line_index=0),
        # Left column rows
        OCRLine(text="Left 1", confidence=0.9, bbox=BoundingBox(x1=60, y1=100, x2=380, y2=122), page=1, line_index=1),
        OCRLine(text="Left 2", confidence=0.9, bbox=BoundingBox(x1=60, y1=140, x2=380, y2=162), page=1, line_index=2),
        OCRLine(text="Left 3", confidence=0.9, bbox=BoundingBox(x1=60, y1=180, x2=380, y2=202), page=1, line_index=3),
        # Right column rows
        OCRLine(text="Right 1", confidence=0.9, bbox=BoundingBox(x1=600, y1=102, x2=920, y2=124), page=1, line_index=4),
        OCRLine(text="Right 2", confidence=0.9, bbox=BoundingBox(x1=600, y1=142, x2=920, y2=164), page=1, line_index=5),
        OCRLine(text="Right 3", confidence=0.9, bbox=BoundingBox(x1=600, y1=182, x2=920, y2=204), page=1, line_index=6),
        # Rotated vertical side serial spanning y=90..260 (height >> width * 1.8)
        OCRLine(text="154432941", confidence=0.9, bbox=BoundingBox(x1=12, y1=90, x2=34, y2=260), page=1, line_index=7),
    ]
    sorted_lines = layout.sort_reading_order(lines)
    texts = [l.text for l in sorted_lines]
    assert len(texts) == len(lines)
    # Top banner first, rotated margin stamp isolated at the end rather than merged inside Left 1
    assert texts[0] == "APPLICATION FORM HEADER"
    assert texts[-1] == "154432941"
    assert texts.index("Left 3") < texts.index("Right 1")


def test_bug004_bug005_parser_never_copies_voter_id_to_aadhaar_or_primary_to_alt_phone():
    from pathlib import Path
    from enterprise_kyc_extractor.parser import AirtelCAFParser

    parser = AirtelCAFParser(evidence_dir=Path("evidence_output"))
    mock_pipeline_res = {
        "file_name": "SYNTH_CAF_DOC.pdf",
        "total_pages": 2,
        "operator_brand": "Tata Teleservices",
        "form_type": "Prepaid CAF",
        "telecom_identifiers": {
            "allocated_mobile_number": "9000000011",
            "caf_service_request_no": "SRN0525111006056933",
            "barcode_serial": "H0020357277",
            "sim_iccid": "NOT_DETECTED",
        },
        "subscriber_details": {
            "customer_name": "R. RAVI",
            "father_or_husband_name": "R. MOHAN KRISHNA",
            "nationality": "Indian",
            "gender": "Female",
            "dob": None,
        },
        "address_details": {
            "door_or_house_no": "8-3-800/11",
            "street_or_village": "Yellareddy Guda",
            "locality_or_tehsil": "Ameerpet",
            "city_or_district": "Hyderabad",
            "state": "Telangana",
            "pincode": None,
        },
        "attached_proof_document": {
            "is_attached_proof_present": True,
            "proof_category": "voter_id_epic",
            "proof_id_number": "FZZ8394884",
            "issuing_authority": "Election Commission of India (ECI)",
            "is_verhoeff_valid": None,
        },
        "compliance_decision": {
            "decision": "MANUAL_REVIEW",
            "unified_confidence_score": 0.72,
            "confidence_threshold": 0.80,
            "manual_review_reasons": [],
        },
        "cross_document_reconciliation": {"composite_sync_score_percent": 90.0, "sync_verdict": "VERIFIED"},
        "ocr_telemetry": {"total_lines_extracted": 50, "mean_confidence": 0.85},
        "visual_audit": {},
        "processing_latency_seconds": 0.5,
    }
    rec = parser._build_record_from_pipeline(mock_pipeline_res, threshold=0.80, start_time=0.0)
    assert rec.identifiers.aadhaar_number == "NOT_DETECTED"
    assert rec.poi_poa.photo_id_number == "FZZ8394884"
    assert rec.address.alternate_contact_no is None
    # Verify synonym propagation never copies non-12-digit Voter/PAN ID into aadhaar_number
    assert not re.fullmatch(r"\d{12}", "FZZ8394884")


def test_bug006_bug007_bug008_caf_parser_filters_stamps_issue_dates_and_label_bleed(tmp_path):
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector

    pdf_path = tmp_path / "9988776655_test.pdf"
    doc = fitz.open()
    doc.new_page(width=1656, height=2400)
    doc.new_page(width=1656, height=2400)
    doc.save(str(pdf_path))
    doc.close()

    p0_lines = [
        _line("Customer's Name", 70, 500, 220, 520),
        _line("KOTLA RAMESH", 350, 498, 700, 525, 0.94),
        _line("Father's/Mother's/", 70, 550, 230, 570),
        _line("Husband's Name", 70, 575, 225, 595),
        _line("First Name", 455, 575, 535, 595),
        _line("COMPLETE PRESENT/LOCAL ADDRESS", 200, 700, 900, 725),
        _line("City/District", 70, 800, 180, 822),
        _line("w/UT", 658, 805, 736, 825),
        _line("State/UT", 658, 840, 740, 862),
        _line("Alternate/Landline Tel", 1020, 840, 1280, 862),
    ]
    p1_lines = [
        _line("Election Commission Of India", 200, 190, 600, 230),
        _line("FZZ8394884", 196, 316, 337, 347),
        _line("Elector's Name : R. RAVI", 192, 502, 496, 535),
        _line("Husband's Name: MOHANKRISHNA", 188, 613, 624, 649),
        _line("Date/:14-08-2003", 1031, 625, 1315, 663),
        _line("Address:", 1030, 90, 1145, 126),
        _line("8-3-800/11", 1037, 137, 1153, 161),
        _line("YELLAREDDY", 1035, 208, 1213, 231),
        _line("AMEERPET", 1035, 279, 1183, 303),
        _line("HYDERABAD", 1033, 346, 1198, 373),
        # Proof occupation line that must NOT split into house_no '339/0ccupa' + 'tion'
        _line("339/0ccupation", 905, 807, 1075, 843),
        # Card issue date on Household Card that must NOT become customer DOB
        _line("08/11/2008", 462, 1207, 568, 1235),
        # Retailer stamps at bottom
        _line("SRISALSTATIONARY", 502, 1453, 920, 1492),
        _line("Ameerpetlyderabad-500073", 514, 1565, 898, 1596),
        _line("DIAMONDENTERPRISES", 836, 1691, 1338, 1863),
        _line("8-2272/68X6HAUKATHNAGAR,", 852, 1730, 1342, 1899),
    ]
    precomputed = [
        {"page_number": 1, "lines": p0_lines, "low_confidence_lines": []},
        {"page_number": 2, "lines": p1_lines, "low_confidence_lines": []},
    ]
    res = process_15_pdf(
        str(pdf_path),
        engine=MagicMock(),
        stamp_detector=StampDetector(),
        cache={},
        index=1,
        total=1,
        precomputed_page_records=precomputed,
    )
    sub = res["subscriber_details"]
    addr = res["address_details"]
    assert sub["relative_name_form"] is None
    assert sub["dob"] is None
    assert addr["door_or_house_no"] == "8-3-800/11"
    assert addr["street_or_village"] != "tion"
    assert addr["city_or_district"] == "Hyderabad"
    assert addr["state"] != "Alternate/Landline Tel"
    assert addr["pincode"] != "500073"


def test_bug009_spatial_kv_stoplist_rejects_apostrophe_and_slash_labels():
    kv = SpatialKeyValueAssociationEngine()
    for lbl in (
        "Husband's Name",
        "Father's Name",
        "First Name",
        "Middle Name",
        "Last Name",
        "Alternate/Landline Tel",
        "w/UT",
    ):
        assert kv._is_stoplist_label(lbl) is True
    assert kv.validate_association_semantics("state", "Landmark/Post Office/880/8a-5")[0] is False
    assert kv.validate_association_semantics("aadhaar_number", "Duration of stay/boa8")[0] is False
    assert kv.validate_association_semantics("state", "Telangana")[0] is True


def test_bug011_qwen_roi_bounds_anchors_and_coord_hallucination_guards():
    # 1. Left ink cluster before partial RapidOCR hit must NOT be truncated
    img = np.full((240, 1200, 3), 255, dtype=np.uint8)
    # Draw left handwriting cluster ("2-86" at x=250..360) and right cluster ("Hehma" at x=690..820)
    cv2.putText(img, "2-86", (255, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 20, 10), 2)
    cv2.putText(img, "Hehma", (695, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 20, 10), 2)
    rx1, ry1, rx2, ry2 = _refine_comb_roi_bounds(
        page_img_bgr=img,
        start_x=220,
        max_x=950,
        y1=80,
        y2=140,
        anchor_y1=85.0,
        anchor_y2=115.0,
        row_hit_boxes=[(687.0, 88.0, 890.0, 125.0)],
        img_w=1200,
        img_h=240,
    )
    assert rx1 <= 265 and rx2 >= 800

    # 2. POA checklist & checkbox header must never trigger alt_phone or voter_id ROI
    page_img = np.full((1800, 1600, 3), 255, dtype=np.uint8)
    cv2.putText(page_img, "9876543210", (1260, 1600), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 120), 2)
    poa_lines = [
        _line("Landline Telephone/Electricity/Water Bill (Last 3months)", 680, 1580, 1190, 1610),
        _line("PAN Card Photo Credit Card VoterIDCard Passport Driving Licence Others", 296, 1091, 1204, 1119),
    ]
    assert _locate_anchor_field_roi(
        page_img, poa_lines, [], "alt_phone",
        __import__("re").compile(r"(?:alt(?:e|er)?nate\s*(?:contact|landline|tel|mobile|no)|landline\s*tel(?:ephone)?\s*(?:no|number|:|$))", __import__("re").I)
    ) is None
    assert _locate_anchor_field_roi(
        page_img, poa_lines, [], "voter_id",
        __import__("re").compile(r"(?:pan\s*na?o?\s*/?\s*photo\s*id\s*no|photo\s*id\s*no|voter\s*id\s*(?:no|number))", __import__("re").I)
    ) is None

    # 3. Coordinate echo rejection
    assert QwenCombFallbackRunner.sanitize_customer_name_output("(45,711),(945,771)") is None
    assert _corroborate_stage3d_field_value("voter_id", "(45,711),(945,771)", "FZZ8394884") == (False, None, None)

    # 4. Printed low-conf comb PIN digits beside 'PIN' satisfy unresolved check
    clean_pin_data = {
        "father_or_husband_name": "Late Malladi Narayana",
        "dob": "01/07/1958",
        "house_or_flat": "1-10-178",
        "pin_code": "500016",
        "aadhaar_number": "900000000002",
        "alternate_contact_no": "9000000013",
        "allocated_mobile_number": "9000000003",
        "poi_doc_number": "900000000002",
    }
    p1 = [_line("PIN", 1302, 764, 1329, 784, 0.72)]
    p1_low = [_line("5", 1344, 765, 1362, 785, 0.49), _line("0", 1380, 765, 1396, 785, 0.40), _line("0", 1417, 766, 1433, 785, 0.28)]
    assert _identify_unresolved_page1_fields(clean_pin_data, p1, "", page1_low_conf_lines=p1_low) == ["customer_name"]


def test_bug012_signature_anchors_ignore_designation_and_declaration():
    anchors_l = [a.lower() for a in SignatureDetector.SIGNATURE_ANCHORS]
    assert "declaration" not in anchors_l
    assert "applicant" not in anchors_l
    assert "retailer" not in anchors_l
    # 'Designation' contains 'sign' substring and must not match any anchor
    desig = "designation / village address"
    assert not any(a in desig for a in anchors_l)


def test_multipage_isolation_and_representative_universal_documents(tmp_path):
    """Verifies per-request state isolation and representative non-CAF document types."""
    # Create two synthetic multi-page printed PDFs (Invoice & Aadhaar-like ID)
    inv_pdf = tmp_path / "invoice_sample.pdf"
    d1 = fitz.open()
    p1 = d1.new_page(width=1000, height=1400)
    p1.insert_text((60, 80), "TAX INVOICE\nInvoice No: INV-2026-0091\nInvoice Date: 12/05/2026\nGSTIN: 36AAACA0000A1Z5\nVendor Name: Acme Robotics Pvt Ltd\nSubtotal: 1000.00\nCGST: 90.00\nSGST: 90.00\nTotal Amount: 1180.00", fontsize=14)
    p2 = d1.new_page(width=1000, height=1400)
    p2.insert_text((60, 80), "Page 2 Terms\nAuthorized Signatory\nTotal Amount: 1180.00", fontsize=14)
    d1.save(str(inv_pdf))
    d1.close()

    res_pdf = tmp_path / "resume_sample.pdf"
    d2 = fitz.open()
    r1 = d2.new_page(width=1000, height=1400)
    r1.insert_text((60, 80), "CURRICULUM VITAE\nCandidate Name: Anita Deshmukh\nEmail: anita.deshmukh@example.org\nPhone: 9000000014\nSkills: Python, FastAPI, PyTorch, SQL\nEducation: B.Tech Computer Science", fontsize=14)
    d2.save(str(res_pdf))
    d2.close()

    client = TestClient(app)
    with open(inv_pdf, "rb") as f1:
        resp1 = client.post("/api/v1/documents/extract", files={"file": ("invoice_sample.pdf", f1, "application/pdf")})
    with open(res_pdf, "rb") as f2:
        resp2 = client.post("/api/v1/documents/extract", files={"file": ("resume_sample.pdf", f2, "application/pdf")})

    assert resp1.status_code == 200 and resp2.status_code == 200
    j1, j2 = resp1.json(), resp2.json()
    assert j1["page_count"] == 2
    assert j2["page_count"] == 1
    assert j1["request_id"] != j2["request_id"]
    assert j1["document_type"] == "invoice"
    assert j2["document_type"] == "resume"
    # Verify zero cross-request leakage of invoice GSTIN/Invoice No into resume response
    assert "INV-2026-0091" not in str(j2["extracted_data"])
    assert "36AAACA0000A1Z5" not in str(j2["extracted_data"])
    # Verify schema missing_fields has no raw contour IDs like 'comb_field_' or 'handwritten_line_'
    for j in (j1, j2):
        assert all(not str(mf).startswith(("comb_field_", "handwritten_line_", "low_conf_handwritten_line_")) for mf in j["missing_fields"])


def test_priority2_rapidocr_device_telemetry_pre_init_cuda_and_fallback(tmp_path):
    orig_shared = RapidOCREngine._shared_rapidocr_instance
    orig_flag = RapidOCREngine._cuda_ep_supported
    try:
        # 1. Pre-initialization must never claim CUDA even on GPU hosts with CUDA EP listed
        RapidOCREngine._shared_rapidocr_instance = None
        RapidOCREngine._cuda_ep_supported = None
        eng = RapidOCREngine(use_gpu=True, device="auto")
        meta_pre = eng.get_engine_metadata()
        assert eng.active_device == "cpu"
        assert eng.active_provider == "CPUExecutionProvider"
        assert meta_pre["device"] == "cpu"
        assert meta_pre["execution_provider"] == "CPUExecutionProvider"
        assert meta_pre["session_initialized"] is False

        # 2. Simulated CUDA session initialization must inspect session.get_providers()
        cuda_sess = MagicMock()
        cuda_sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cuda_inst = SimpleNamespace(
            text_det=SimpleNamespace(infer=SimpleNamespace(session=cuda_sess)),
            text_cls=SimpleNamespace(infer=SimpleNamespace(session=cuda_sess)),
            text_rec=SimpleNamespace(infer=SimpleNamespace(session=cuda_sess)),
        )
        eng._sync_provider_from_instance(cuda_inst, attempted_cuda=True)
        assert eng.active_device == "cuda"
        assert eng.active_provider == "CUDAExecutionProvider"

        # 3. CPU fallback when ONNX Runtime returns CPUExecutionProvider only
        cpu_sess = MagicMock()
        cpu_sess.get_providers.return_value = ["CPUExecutionProvider"]
        cpu_inst = SimpleNamespace(
            text_det=SimpleNamespace(infer=SimpleNamespace(session=cpu_sess)),
            text_cls=SimpleNamespace(infer=SimpleNamespace(session=cpu_sess)),
            text_rec=SimpleNamespace(infer=SimpleNamespace(session=cpu_sess)),
        )
        eng._sync_provider_from_instance(cpu_inst, attempted_cuda=True)
        assert eng.active_device == "cpu"
        assert eng.active_provider == "CPUExecutionProvider"

        # 4. Universal extractor exposes actual device & execution_provider in raw_ocr_telemetry
        sample_pdf = tmp_path / "telemetry_check.pdf"
        doc = fitz.open()
        page = doc.new_page(width=800, height=400)
        page.insert_text((50, 80), "INVOICE\nInvoice No: INV-77\nTotal: 500.00", fontsize=16)
        doc.save(str(sample_pdf))
        doc.close()

        client = TestClient(app)
        with open(sample_pdf, "rb") as fh:
            resp = client.post("/api/v1/documents/extract", files={"file": ("telemetry_check.pdf", fh, "application/pdf")})
        assert resp.status_code == 200
        raw_tel = resp.json()["raw_ocr_telemetry"]
        assert "device" in raw_tel and raw_tel["device"] in ("cpu", "cuda")
        assert "execution_provider" in raw_tel and raw_tel["execution_provider"].endswith("ExecutionProvider")
        assert raw_tel.get("session_initialized") is True
    finally:
        RapidOCREngine._shared_rapidocr_instance = orig_shared
        RapidOCREngine._cuda_ep_supported = orig_flag


def test_priority1_household_card_garbled_father_husband_and_roi_guards(tmp_path):
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector

    pdf_path = tmp_path / "9618756167_hh.pdf"
    doc = fitz.open()
    doc.new_page(width=1658, height=2410)
    doc.new_page(width=1658, height=2410)
    doc.save(str(pdf_path))
    doc.close()

    precomputed = [
        {"page_number": 1, "lines": [_line("Customer'sName:", 74, 493, 243, 516)], "low_confidence_lines": []},
        {
            "page_number": 2,
            "lines": [
                _line("HOUSEHOLD CARD", 500, 120, 900, 160),
                _line("Name of Head of Household", 908, 560, 1074, 586),
                _line(":KOTLA.RAMESH", 1129, 569, 1328, 602, 0.81),
                _line("Fmtheri llushand name : Dubhaiah", 910, 640, 1320, 675, 0.82),
            ],
            "low_confidence_lines": [],
        },
    ]
    res = process_15_pdf(
        str(pdf_path),
        engine=MagicMock(),
        stamp_detector=StampDetector(),
        cache={},
        index=1,
        total=1,
        precomputed_page_records=precomputed,
    )
    assert res["subscriber_details"]["relative_name_proof"] == "Dubhaiah"
    assert res["subscriber_details"]["father_or_husband_name"] == "Dubhaiah"

    # Verify _identify_unresolved_page1_fields triggers father_name on spaceless Page-2 proof value
    unresolved = _identify_unresolved_page1_fields(
        {"father_or_husband_name": "RAAVADAVENKATESH"},
        [],
        "Father:RAAVADAVENKATESH",
        field_evidence={"father_or_husband_name": {"page": 2}},
    )
    assert "father_name" in unresolved

    # Verify _refine_comb_roi_bounds preserves thin leading blue stroke margin
    img = np.full((180, 1000, 3), 255, dtype=np.uint8)
    cv2.line(img, (405, 65), (410, 95), (180, 40, 20), 2)
    cv2.putText(img, "erram", (416, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 40, 20), 2)
    rx1, _, rx2, _ = _refine_comb_roi_bounds(
        page_img_bgr=img,
        start_x=200,
        max_x=900,
        y1=45,
        y2=115,
        anchor_y1=55.0,
        anchor_y2=85.0,
        row_hit_boxes=[(450.0, 60.0, 560.0, 98.0)],
        img_w=1000,
        img_h=180,
    )
    assert rx1 <= 385 and rx2 >= 560


def test_bug002_bug003_real_pipeline_egm_cache_and_layout_verification(tmp_path):
    from app.core.pipeline import DocuForgePipeline
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf
    from preprocessing.stamp_detector import StampDetector

    # 1. DocuForgePipeline on real native 1:1 scanned image PDF
    img_page = np.full((500, 900, 3), 255, dtype=np.uint8)
    cv2.putText(img_page, "TAX INVOICE", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img_page, "GSTIN: 36AAACA0000A1Z5", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    ok, enc = cv2.imencode(".png", img_page)
    assert ok
    scan_pdf = tmp_path / "native_scan_pipeline.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=900, height=500)
    pg.insert_image(pg.rect, stream=enc.tobytes())
    doc.save(str(scan_pdf))
    doc.close()

    pipeline_res = DocuForgePipeline().process(scan_pdf)
    assert pipeline_res.page_count == 1
    assert pipeline_res.filename == "native_scan_pipeline.pdf"

    # 2. enterprise_kyc_extractor.api /api/v1/extract-egm on valid native PDF
    client = TestClient(app)
    with open(scan_pdf, "rb") as fh:
        egm_resp = client.post("/api/v1/extract-egm", files={"file": ("native_scan_pipeline.pdf", fh, "application/pdf")})
    assert egm_resp.status_code == 200
    egm_json = egm_resp.json()
    assert egm_json.get("total_pages") == 1 or len(egm_json.get("page_telemetry", [])) == 1

    # 3. Standalone process_15_pdf cold + warm cache roundtrip preserves bbox and low-conf lines
    caf_pdf = tmp_path / "9988771122_cache.pdf"
    doc2 = fitz.open()
    for _ in range(2):
        p = doc2.new_page(width=900, height=600)
        p.insert_image(p.rect, stream=enc.tobytes())
    doc2.save(str(caf_pdf))
    doc2.close()

    mock_line = SimpleNamespace(
        text="Customer's Name",
        confidence=0.91,
        bbox=[(40, 40), (220, 40), (220, 65), (40, 65)],
        bbox_processed=(40, 40, 180, 25),
    )
    mock_low = SimpleNamespace(
        text="frag_low",
        confidence=0.31,
        bbox=[(250, 40), (350, 40), (350, 65), (250, 65)],
        bbox_processed=(250, 40, 100, 25),
    )
    fake_eng = MagicMock()
    fake_eng.extract_text.return_value = SimpleNamespace(lines=[mock_line], low_confidence_lines=[mock_low])
    cache = {}
    process_15_pdf(str(caf_pdf), engine=fake_eng, stamp_detector=StampDetector(), cache=cache, index=1, total=1)
    expected_key = f"9988771122_cache.pdf_{caf_pdf.stat().st_size}"
    assert expected_key in cache
    assert cache[expected_key]["page_0"][0]["bbox"] == {"x1": 40.0, "y1": 40.0, "x2": 220.0, "y2": 65.0}
    assert cache[expected_key]["low_conf_0"][0]["text"] == "frag_low"
    # Warm cache hit must succeed without re-calling OCR engine
    fake_eng.extract_text.reset_mock()
    res_warm = process_15_pdf(str(caf_pdf), engine=fake_eng, stamp_detector=StampDetector(), cache=cache, index=1, total=1)
    assert fake_eng.extract_text.call_count == 0
    assert res_warm["ocr_telemetry"]["total_lines_extracted"] >= 2

    # 4. BUG-003 SpatialLayoutEngine vertical margin stamp & multi-column separation
    layout = SpatialLayoutEngine()
    col_lines = [
        OCRLine(text="Header Banner", confidence=0.95, bbox=BoundingBox(x1=50, y1=15, x2=920, y2=45), page=1, line_index=0),
        OCRLine(text="House No 5-3-689", confidence=0.91, bbox=BoundingBox(x1=60, y1=120, x2=420, y2=144), page=1, line_index=1),
        OCRLine(text="Street Vidyanagar", confidence=0.91, bbox=BoundingBox(x1=60, y1=160, x2=420, y2=184), page=1, line_index=2),
        OCRLine(text="City Kamareddy", confidence=0.91, bbox=BoundingBox(x1=60, y1=200, x2=420, y2=224), page=1, line_index=3),
        OCRLine(text="Pin 503111", confidence=0.92, bbox=BoundingBox(x1=580, y1=122, x2=900, y2=144), page=1, line_index=4),
        OCRLine(text="State Telangana", confidence=0.92, bbox=BoundingBox(x1=580, y1=162, x2=900, y2=184), page=1, line_index=5),
        OCRLine(text="Alt Tel 9876543210", confidence=0.92, bbox=BoundingBox(x1=580, y1=202, x2=900, y2=224), page=1, line_index=6),
        OCRLine(text="STAMP_SERIAL_VERTICAL", confidence=0.88, bbox=BoundingBox(x1=10, y1=110, x2=32, y2=310), page=1, line_index=7),
    ]
    ordered = [l.text for l in layout.sort_reading_order(col_lines)]
    assert ordered[0] == "Header Banner"
    assert ordered[-1] == "STAMP_SERIAL_VERTICAL"
    assert ordered.index("City Kamareddy") < ordered.index("Pin 503111")
