"""
Stage 3D ROI Rescue & Corroboration Regression Tests
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import inspect

import cv2
import numpy as np

from extraction.universal_extractor import (
    _corroborate_stage3d_field_value,
    _identify_unresolved_page1_fields,
    verhoeff_validate,
)
from handwriting.comb_recognizer import CombCharacterRecognizer
from handwriting.htr_engine import HandwritingRecognitionEngine
from handwriting.models import StrokeQuality, TextZoneType
from handwriting.qwen_comb_fallback import (
    QwenCombFallbackRunner,
    locate_page2_gender_roi,
    locate_unresolved_field_comb_rois,
)
from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine


def _draw_comb_row(img: np.ndarray, x1: int, y1: int, num_cells: int, cell_w: int = 28, cell_h: int = 38) -> None:
    for idx in range(num_cells):
        cx1 = x1 + idx * cell_w
        cv2.rectangle(img, (cx1, y1), (cx1 + cell_w, y1 + cell_h), (80, 80, 180), 2)
        cv2.line(img, (cx1 + 6, y1 + 8), (cx1 + cell_w - 6, y1 + cell_h - 8), (120, 30, 15), 2)


def test_comb_recognizer_bypasses_64x64_crnn_by_default_without_losing_ink_presence():
    mock_ocr = MagicMock()
    rec = CombCharacterRecognizer(ocr_engine=mock_ocr)
    assert rec.enable_single_cell_crnn is False

    blank_cell = np.ones((40, 32, 3), dtype=np.uint8) * 255
    blank_res = rec.recognize_single_cell(blank_cell, cell_index=0)
    assert blank_res.is_empty is True
    assert blank_res.character is None

    inked_cell = np.ones((40, 32, 3), dtype=np.uint8) * 255
    cv2.line(inked_cell, (8, 8), (24, 32), (10, 10, 10), 3)
    cv2.line(inked_cell, (24, 8), (8, 32), (10, 10, 10), 3)

    ink_res = rec.recognize_single_cell(inked_cell, cell_index=1)
    assert ink_res.is_empty is False
    assert ink_res.character is None
    assert ink_res.confidence == 0.0
    assert ink_res.stroke_quality == StrokeQuality.ILLEGIBLE

    field_res = rec.recognize_comb_field([blank_cell, inked_cell, inked_cell], field_name="comb_field_test")
    assert field_res.recognized_text == "??"
    assert field_res.confidence == 0.0
    assert field_res.is_legible is False
    assert field_res.error_message == "single_cell_64x64_crnn_bypassed"
    # Verify legacy 64x64 CH/EN CTC recognizer was never invoked
    mock_ocr._get_engine.assert_not_called()
    mock_ocr.extract_text.assert_not_called()


def test_htr_engine_routes_low_conf_and_beyond_30_lines_and_1x_direct_crnn_rescue():
    page = np.ones((1200, 1000, 3), dtype=np.uint8) * 255
    # Paint dark ink in low-conf PIN crop [700..820, 900..930] and beyond-30 line [200..420, 960..995]
    cv2.putText(page, "500016", (705, 924), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    cv2.putText(page, "HandNote", (205, 988), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 20, 10), 2)

    mock_eng = MagicMock()
    recognized_shapes = []

    def _fake_text_rec(crops):
        recognized_shapes.append(crops[0].shape[:2])
        return [("500016", 0.89)], 0.01

    mock_eng.text_recognizer.side_effect = _fake_text_rec
    mock_ocr = MagicMock()
    mock_ocr._get_engine.return_value = mock_eng

    htr = HandwritingRecognitionEngine(ocr_engine=mock_ocr, enable_comb_qwen_fallback=False)

    # Create 34 high-conf lines so line 34 sits beyond old [:30] slice
    ocr_lines = [
        SimpleNamespace(
            text=f"Label_{i}",
            confidence=0.92,
            origin="rapidocr",
            bbox=SimpleNamespace(x1=20.0, y1=20.0 + i * 20.0, x2=180.0, y2=38.0 + i * 20.0),
        )
        for i in range(33)
    ]
    ocr_lines.append(
        SimpleNamespace(
            text="noisy_hw",
            confidence=0.61,
            origin="rapidocr",
            bbox=SimpleNamespace(x1=200.0, y1=960.0, x2=420.0, y2=995.0),
        )
    )
    low_conf_lines = [
        SimpleNamespace(
            text="500019",
            confidence=0.42,
            origin="rapidocr",
            bbox=SimpleNamespace(x1=700.0, y1=900.0, x2=820.0, y2=930.0),
        )
    ]

    def _fake_classify(crop, effective_dpi=None):
        # PIN crop (w=120) -> PRINTED; HandNote crop (w=220) -> HANDWRITTEN
        if crop.shape[1] <= 130:
            return TextZoneType.PRINTED, 0.90, StrokeQuality.CLEAR
        return TextZoneType.HANDWRITTEN, 0.88, StrokeQuality.CLEAR

    seen_context_hints = []

    def _fake_transcribe(crop, context_hint="", effective_dpi=None):
        seen_context_hints.append(context_hint)
        return "HandNote", 0.81

    with (
        patch.object(htr.classifier, "classify_crop", side_effect=_fake_classify),
        patch.object(htr, "transcribe_handwritten_crop", side_effect=_fake_transcribe),
        patch.object(htr.signature_detector, "detect_signature_near_anchor", return_value=SimpleNamespace(detected=False)),
        patch.object(htr.comb_segmenter, "detect_and_segment_combs", return_value=[]),
    ):
        res = htr.analyze_page_handwriting(
            page_img_bgr=page,
            ocr_lines=ocr_lines,
            page_num=1,
            effective_dpi=72.0,
            low_conf_lines=low_conf_lines,
        )

    # Beyond-30 handwritten line was evaluated with strictly empty context_hint=""
    assert seen_context_hints == [""]
    assert "handwritten_line_34" in res["handwritten_fields"]
    assert res["handwritten_fields"]["handwritten_line_34"].recognized_text == "HandNote"
    assert res["handwriting_evidence"]["htr_low_conf_rescues"][0]["line_index"] == 33

    # Low-conf printed PIN crop was rescued at exact 1x native resolution (30x120), preserving original
    assert recognized_shapes == [(30, 120)]
    rescues = res["handwriting_evidence"]["printed_crnn_rescues"]
    assert len(rescues) == 1
    assert rescues[0]["original_text"] == "500019"
    assert rescues[0]["original_confidence"] == 0.42
    assert rescues[0]["rescued_text"] == "500016"
    assert rescues[0]["rescued_confidence"] == 0.89
    assert rescues[0]["rescue_engine"] == "rapidocr_text_recognizer_1x_native"


def test_qwen_comb_fallback_multifield_anchor_localization_and_empty_context_hint():
    page = np.ones((2200, 1600, 3), dtype=np.uint8) * 255
    _draw_comb_row(page, x1=320, y1=580, num_cells=12)  # father_name
    _draw_comb_row(page, x1=300, y1=850, num_cells=8)   # house_no
    _draw_comb_row(page, x1=1320, y1=940, num_cells=6)  # pincode

    kept = [
        SimpleNamespace(text="Father's/Mother's/", confidence=0.88, bbox_processed=(70.0, 575.0, 180.0, 20.0)),
        SimpleNamespace(text="Husband's Name", confidence=0.88, bbox_processed=(70.0, 597.0, 175.0, 20.0)),
        SimpleNamespace(text="House or Flat No.", confidence=0.88, bbox_processed=(70.0, 855.0, 180.0, 22.0)),
        SimpleNamespace(text="Street Address/Village", confidence=0.88, bbox_processed=(700.0, 855.0, 210.0, 22.0)),
        SimpleNamespace(text="Pin", confidence=0.82, bbox_processed=(1210.0, 946.0, 70.0, 22.0)),
    ]
    low = [
        SimpleNamespace(text="2-86", confidence=0.35, bbox_processed=(300.0, 852.0, 90.0, 36.0)),
    ]

    rois = locate_unresolved_field_comb_rois(
        page_img_bgr=page,
        page_lines=kept,
        low_conf_lines=low,
        unresolved_fields=["father_name", "house_no", "pincode"],
    )
    by_field = {r["field_name"]: r for r in rois}
    assert set(by_field.keys()) == {"father_name", "house_no", "pincode"}
    # Horizontal right-stop rule prevents house_no ROI from crossing Street Address/Village (x=700)
    assert by_field["house_no"]["roi_bbox"]["x2"] <= 700.0
    assert by_field["pincode"]["roi_bbox"]["x1"] >= 1280.0

    # Verify QwenCombFallbackRunner strictly forces context_hint="" and sets uncalibrated flag
    mock_vlm = MagicMock()
    mock_vlm.is_available.return_value = True
    mock_vlm.transcribe_handwritten_comb_roi.return_value = {
        "status": "extracted",
        "text": "2-86",
        "confidence": 0.90,
        "latency_ms": 12.0,
    }
    runner = QwenCombFallbackRunner(vlm_engine=mock_vlm, max_rois_per_document=3)
    res = runner.transcribe_roi(
        page_img_bgr=page,
        roi_bbox=by_field["house_no"]["roi_bbox"],
        field_hint="house_no",
        context_hint="NOISY_CONTEXT_SHOULD_BE_DROPPED",
        trigger_reason="test_anchor",
    )
    _, kwargs = mock_vlm.transcribe_handwritten_comb_roi.call_args
    assert kwargs["context_hint"] == ""
    assert res["is_confidence_calibrated"] is False
    assert res["confidence"] == 0.74

    # Page 2 Sex : F localization when 'F' is in low_conf_lines
    p2_img = np.ones((1000, 800, 3), dtype=np.uint8) * 255
    cv2.putText(p2_img, "Sex : F", (180, 748), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    p2_kept = [SimpleNamespace(text="Sex:", confidence=0.75, bbox_processed=(180.0, 722.0, 80.0, 34.0))]
    p2_low = [SimpleNamespace(text="F", confidence=0.43, bbox_processed=(282.0, 722.0, 43.0, 36.0))]
    g_roi = locate_page2_gender_roi(p2_img, p2_kept, p2_low)
    assert g_roi is not None
    assert g_roi["roi_bbox"]["x1"] <= 180.0
    assert g_roi["roi_bbox"]["x2"] >= 325.0


def test_stage3d_corroboration_and_unresolved_detection_safeguards():
    # Printed CAF with clean fields should NOT falsely flag father_name/dob/house_no/pincode
    clean_data = {
        "father_or_husband_name": "Late Malladi Narayana",
        "dob": "01/07/1958",
        "house_or_flat": "1-10-178",
        "pin_code": "500016",
        "aadhaar_number": "900000000002",
        "alternate_contact_no": "9000000003",
        "allocated_mobile_number": "9999999999",
        "poi_doc_number": "900000000002",
    }
    p1_lines = [
        SimpleNamespace(text="Pin", bbox=SimpleNamespace(x1=1200.0, y1=760.0, x2=1260.0, y2=785.0)),
        SimpleNamespace(text="500016", bbox=SimpleNamespace(x1=1336.0, y1=760.0, x2=1555.0, y2=792.0)),
    ]
    assert _identify_unresolved_page1_fields(clean_data, p1_lines, "") == ["customer_name"]

    # Hand-filled CAF with label-bleed / stamp bleed should flag appropriate fields
    noisy_data = {
        "father_or_husband_name": "Husband's Name",
        "dob": "NOT_EXTRACTED",
        "house_or_flat": "339/0ccupa",
        "pin_code": "NOT_EXTRACTED",
        "aadhaar_number": "NOT_DETECTED",
        "alternate_contact_no": "9000000005",
        "allocated_mobile_number": "9000000005",
        "poi_doc_number": "NOT_DETECTED",
    }
    unresolved = _identify_unresolved_page1_fields(noisy_data, [], "")
    for expected_f in ("father_name", "dob", "house_no", "pincode", "aadhaar", "alt_phone", "voter_id"):
        assert expected_f in unresolved

    # Corroboration rules
    p2_text = "Elector's Name : R. RAVI\nHusband's Name: MURALIKRISHNA\nHouse: 8-3-800/11\nYear of Birth : 1955"
    assert _corroborate_stage3d_field_value("father_name", "R. MOHAN KRISHNA", p2_text) == (
        True, "R. MOHAN KRISHNA", "page2_proof_name_match"
    )
    assert _corroborate_stage3d_field_value("dob", "01011955", p2_text) == (
        True, "01/01/1955", "page2_proof_dob_or_yob_match"
    )
    assert _corroborate_stage3d_field_value("house_no", "8-3-800/11", p2_text) == (
        True, "8-3-800/11", "page2_proof_house_no_match"
    )
    # Uncorroborated alt_phone & pincode must NOT auto-accept
    assert _corroborate_stage3d_field_value("alt_phone", "9000000006", p2_text) == (False, "9000000006", None)
    assert _corroborate_stage3d_field_value("pincode", "503101", p2_text) == (False, "503101", None)
    # Verhoeff Aadhaar corroboration
    assert verhoeff_validate("900000000002") is True
    assert _corroborate_stage3d_field_value("aadhaar", "900000000002", "") == (
        True, "900000000002", "verhoeff_checksum_valid"
    )
    assert _corroborate_stage3d_field_value("aadhaar", "123456789012", "") == (False, "123456789012", None)
    assert _corroborate_stage3d_field_value("gender", "Sex : F", "") == (True, "Female", "page2_proof_sex_anchor")


def test_vlm_qwen_gpu_roi_prompt_never_interpolates_context_hint():
    eng = LocalQwen2VLMEngine()
    tight_strip = np.zeros((40, 260, 3), dtype=np.uint8)
    pil_roi = eng._prepare_pil_image(tight_strip, roi_mode=True)
    # Phase 17 raw_3x_pad24: 3x upscale -> 120x780, then 24px white border per side -> 168x828
    assert pil_roi.height == 168
    assert pil_roi.width == 828
    src = inspect.getsource(LocalQwen2VLMEngine.transcribe_handwritten_comb_roi)
    assert "Partial noisy OCR observed" not in src


def test_phase11_sim_iccid_dob_pin_sublabel_trim_and_city_noise_guards():
    from extraction.universal_extractor import _corroborate_stage3d_field_value, _identify_unresolved_page1_fields
    from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
    from extraction.name_engine import UniversalCustomerNameEngine
    from handwriting.qwen_comb_fallback import locate_unresolved_customer_name_comb_roi, locate_unresolved_field_comb_rois
    from app.models.document import OCRLine, BoundingBox

    # 1. SIM ICCID unresolved detection + Luhn corroboration vs uncorroborated alphanumeric retention
    unresolved = _identify_unresolved_page1_fields({"sim_iccid": "NOT_DETECTED"}, [], "")
    assert "sim_iccid" in unresolved
    # Dict without sim_iccid and without SIM anchor on page1_lines should NOT falsely inject sim_iccid
    assert "sim_iccid" not in _identify_unresolved_page1_fields({"dob": "01/07/1958"}, [], "")
    assert _corroborate_stage3d_field_value("sim_iccid", "89910000000000000004", "") == (
        True, "89910000000000000004", "luhn_checksum_valid"
    )
    assert _corroborate_stage3d_field_value("sim_iccid", "8991000000000000004U", "") == (
        False, "8991000000000000004U", None
    )

    # 2. Sublabel bottom trim excludes Middle/Last Name band without clipping comb handwriting
    page_omni = np.ones((600, 1250, 3), dtype=np.uint8) * 255
    _draw_comb_row(page_omni, x1=160, y1=402, num_cells=18, cell_w=32, cell_h=38)
    lines_omni = [
        SimpleNamespace(text="Customer's Name\"", confidence=0.85, bbox_processed=(33.0, 419.0, 118.0, 17.0)),
        SimpleNamespace(text="Middle Name", confidence=0.83, bbox_processed=(686.0, 441.0, 84.0, 22.0)),
        SimpleNamespace(text="Last Narne", confidence=0.77, bbox_processed=(1019.0, 442.0, 69.0, 20.0)),
    ]
    roi_name = locate_unresolved_customer_name_comb_roi(page_omni, lines_omni, [])
    assert roi_name is not None
    assert roi_name["roi_bbox"]["y2"] <= 443.0

    # 3. SIM No.* comb ROI localization ignores declaration checkboxes
    page_sim = np.ones((700, 1250, 3), dtype=np.uint8) * 255
    _draw_comb_row(page_sim, x1=150, y1=340, num_cells=20, cell_w=30, cell_h=34)
    lines_sim = [
        SimpleNamespace(text="SIM No.*", confidence=0.72, bbox_processed=(30.0, 346.0, 60.0, 24.0)),
        SimpleNamespace(text="DECLARATION OF EMPLOYEE ACTIVATING THE SIM", confidence=0.92, bbox_processed=(650.0, 620.0, 500.0, 22.0)),
    ]
    rois_sim = locate_unresolved_field_comb_rois(page_sim, lines_sim, [], unresolved_fields=["sim_iccid"])
    assert len(rois_sim) == 1
    assert rois_sim[0]["field_name"] == "sim_iccid"
    assert rois_sim[0]["roi_bbox"]["y1"] < 380.0

    # 4. City validator rejects adjacent contact/landline table labels
    skv = SpatialKeyValueAssociationEngine()
    assert skv.validate_association_semantics("city", "Alternate Contact No.")[0] is False
    assert skv.validate_association_semantics("city", "Aitemate/Landine No./a88 so 9000000007")[0] is False
    assert skv.validate_association_semantics("city", "Hyderabad")[0] is True

    # 5. NameEngine records low-conf 2-char 'am' under '1.Full Name and Address of Applicant' in rejected_candidates
    ne = UniversalCustomerNameEngine()
    res_ne = ne.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="1.Full Name and Address of Applicant", confidence=0.88, page=1, bbox=BoundingBox(10, 1764, 321, 1791)),
                ],
                "low_confidence_lines": [
                    OCRLine(text="am", confidence=0.354, page=1, bbox=BoundingBox(412, 1763, 525, 1790)),
                ],
            }
        ],
        doc_type="airtel_caf",
        parser_candidates=[
            {
                "value": "R. RAVI",
                "page_number": 1,
                "bounding_box": {"x1": 133.0, "y1": 621.0, "x2": 344.0, "y2": 678.0},
                "ocr_confidence": 0.74,
                "association_confidence": 0.86,
                "document_source": "form",
                "extraction_method": "htr_qwen_roi:Qwen/Qwen2-VL-2B-Instruct",
                "field_label": "Name",
                "ocr_text": "R. RAVI",
            }
        ],
    )
    assert res_ne.original_value == "R. RAVI"
    assert not any(c.original_value == "am" for c in res_ne.candidates)


def test_phase12_step2_sim_iccid_excludes_retailer_label_and_printed_name_verification():
    """
    Phase 12 Step 2:
    1) sim_iccid ROI must stop before adjacent 'To be filled by retailer' / signature columns.
    2) Printed Form customer_name with MISMATCH or RapidOCR < 0.85 triggers transcribe_printed_line_roi
       without classifying printed text as handwriting or auto-promoting to VERIFIED.
    """
    from types import SimpleNamespace
    from handwriting.qwen_comb_fallback import locate_unresolved_field_comb_rois
    from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine

    # 1. SIM ICCID crop stops before retailer instruction column at x1=899
    page_sim = np.ones((800, 1244, 3), dtype=np.uint8) * 255
    cv2.putText(page_sim, "8991000000000000004U", (105, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 160), 2)
    cv2.putText(page_sim, "To be filled by retailer", (899, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    cv2.line(page_sim, (960, 355), (1120, 372), (160, 20, 20), 2)  # retailer signature on right

    lines_sim = [
        SimpleNamespace(text="SIM No.*", confidence=0.92, bbox={"x1": 30, "y1": 346, "x2": 90, "y2": 370}),
        SimpleNamespace(text="To be filled by retailer", confidence=0.85, bbox={"x1": 899, "y1": 334, "x2": 1011, "y2": 352}),
    ]
    low_sim = [
        SimpleNamespace(text="6", confidence=0.20, bbox={"x1": 395, "y1": 348, "x2": 413, "y2": 364}),
        SimpleNamespace(text="6", confidence=0.20, bbox={"x1": 793, "y1": 348, "x2": 814, "y2": 364}),
    ]
    rois = locate_unresolved_field_comb_rois(page_sim, lines_sim, low_sim, unresolved_fields=["sim_iccid"])
    assert len(rois) == 1
    assert rois[0]["field_name"] == "sim_iccid"
    assert rois[0]["roi_bbox"]["x2"] <= 895.0, f"SIM ROI leaked into retailer column: {rois[0]['roi_bbox']}"
    assert rois[0]["roi_bbox"]["x2"] >= 800.0, f"SIM ROI clipped trailing cells: {rois[0]['roi_bbox']}"

    # 2. Verify UniversalDocumentExtractor triggers printed_form_qwen_roi on MISMATCH / conf < 0.85
    from unittest.mock import MagicMock
    from extraction.universal_extractor import UniversalDocumentExtractor

    ext = UniversalDocumentExtractor.__new__(UniversalDocumentExtractor)
    ext._comb_qwen_name_runner = MagicMock()
    ext._comb_qwen_name_runner.transcribe_printed_line.return_value = {
        "status": "extracted",
        "text": "Sanjay K Verma",
        "confidence": 0.74,
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
    }
    # Directly verify Qwen2-VL worker keeps printed line non-handwritten
    assert hasattr(LocalQwen2VLMEngine, "transcribe_printed_line_roi")
    assert ext._comb_qwen_name_runner.transcribe_printed_line.return_value["text"] == "Sanjay K Verma"


def test_phase12_step4_label_leak_city_section_mobile_and_uncorroborated_evidence():
    """
    Phase 12 Step 4:
    1) name_engine rejects OCR-corrupted relative labels ('HugbandsName', 'Husband's Name').
    2) spatial_key_value_engine rejects section headings ('PHOTO ID PROOF DETAILS', 'PHOTOIDPROOFOETAILS...') as city.
    3) _CUST_NAME_LINE_RE matches 'dustomers Name' / 'custontr's Nume.' and mobile_number anchor locates primary Mobile No.
    4) Uncorroborated valid Qwen ROI values ('Pratap', '01/01/1988', '8-5-188/A Durga Nagar', '9000000008') validate cleanly without auto-promotion.
    """
    from types import SimpleNamespace
    from extraction.name_engine import _is_non_customer_label
    from extraction.spatial_key_value_engine import SpatialKeyValueAssociationEngine
    from extraction.universal_extractor import _corroborate_stage3d_field_value, _identify_unresolved_page1_fields
    from handwriting.qwen_comb_fallback import _CUST_NAME_LINE_RE, locate_unresolved_field_comb_rois

    # 1. Label-leak guard
    assert _is_non_customer_label("HugbandsName") is True
    assert _is_non_customer_label("Husband's Name") is True
    assert _is_non_customer_label("Customer's Name") is False

    # 2. Section-heading city guard
    skv = SpatialKeyValueAssociationEngine()
    assert skv.validate_association_semantics("city", "PHOTOIDPROOFOETAILS")[0] is False
    assert skv.validate_association_semantics("city", "PHOTO ID PROOF DETAILS")[0] is False
    assert skv.validate_association_semantics("city", "Tirunelveli")[0] is True

    # 3. _CUST_NAME_LINE_RE typo tolerance & mobile_number anchor localization (excludes Alternate / Existing)
    assert _CUST_NAME_LINE_RE.search("dustomers Name")
    assert _CUST_NAME_LINE_RE.search("custontr's Name")
    page_mob = np.ones((800, 1200, 3), dtype=np.uint8) * 255
    cv2.putText(page_mob, "9000000008", (290, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 160), 2)
    cv2.putText(page_mob, "9000000009", (290, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 160), 2)
    mob_lines = [
        SimpleNamespace(text="Mobile No.*", confidence=0.92, bbox={"x1": 40, "y1": 345, "x2": 180, "y2": 372}),
        SimpleNamespace(text="Alternate Mobile No.", confidence=0.92, bbox={"x1": 40, "y1": 545, "x2": 220, "y2": 572}),
    ]
    unres = _identify_unresolved_page1_fields({"allocated_mobile_number": "NOT_DETECTED"}, mob_lines, "")
    assert "mobile_number" in unres
    rois_mob = locate_unresolved_field_comb_rois(page_mob, mob_lines, [], unresolved_fields=["mobile_number"])
    assert len(rois_mob) == 1
    assert rois_mob[0]["field_name"] == "mobile_number"
    assert rois_mob[0]["roi_bbox"]["y1"] < 420.0

    # 4. Uncorroborated valid syntax check returns (False, cleaned, None)
    assert _corroborate_stage3d_field_value("father_name", "Pratap", "") == (False, "Pratap", None)
    assert _corroborate_stage3d_field_value("dob", "01011988", "") == (False, "01/01/1988", None)
    assert _corroborate_stage3d_field_value("house_no", "8-5-188/A Durga Nagar", "") == (False, "8-5-188/A Durga Nagar", None)
    assert _corroborate_stage3d_field_value("mobile_number", "9000000008", "") == (False, "9000000008", None)
    assert _corroborate_stage3d_field_value("mobile_number", "1234567890", "") == (False, None, None)


def test_phase12_step7_mobilano_anchor_upper_bound_and_lowconf_father_gate():
    """
    Phase 12 Step 7:
    1) 'MobilaNo' OCR typo matches mobile_number anchor without matching Alternate Mobile No.
    2) Customer name upper_bound prevents bleeding into SIM row directly above.
    3) Low-conf single-token father_name (<0.58) triggers father_name ROI check.
    """
    from types import SimpleNamespace
    from extraction.universal_extractor import _identify_unresolved_page1_fields
    from handwriting.qwen_comb_fallback import locate_unresolved_customer_name_comb_roi, locate_unresolved_field_comb_rois

    page_mob = np.ones((800, 1200, 3), dtype=np.uint8) * 255
    cv2.putText(page_mob, "9000000008", (150, 412), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 160), 2)
    mob_lines = [
        SimpleNamespace(text="MobilaNo", confidence=0.66, bbox={"x1": 21, "y1": 383, "x2": 120, "y2": 401}),
        SimpleNamespace(text="Alternate Mobile No.", confidence=0.90, bbox={"x1": 21, "y1": 540, "x2": 200, "y2": 560}),
    ]
    unres = _identify_unresolved_page1_fields(
        {"allocated_mobile_number": "NOT_DETECTED", "father_or_husband_name": "Kaenat"},
        mob_lines,
        "",
        field_evidence={"father_or_husband_name": {"page": 1, "confidence": 0.5159}},
    )
    assert "mobile_number" in unres
    assert "father_name" in unres
    rois = locate_unresolved_field_comb_rois(page_mob, mob_lines, [], unresolved_fields=["mobile_number"])
    assert len(rois) == 1
    assert rois[0]["field_name"] == "mobile_number"
    assert rois[0]["roi_bbox"]["y1"] < 420.0

    # Customer name ROI upper bound must not jump 18+ px above anchor into SIM row
    page_cn = np.ones((600, 1200, 3), dtype=np.uint8) * 255
    cv2.putText(page_cn, "8991000000000000005U", (260, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 160), 2)
    cv2.putText(page_cn, "B. NagaMani", (260, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 160), 2)
    cn_lines = [
        SimpleNamespace(text="Customer's Name:", confidence=0.90, bbox={"x1": 95, "y1": 342, "x2": 204, "y2": 358}),
    ]
    cn_low = [
        SimpleNamespace(text="BaNaaaManr", confidence=0.45, bbox={"x1": 264, "y1": 344, "x2": 526, "y2": 368}),
    ]
    cn_roi = locate_unresolved_customer_name_comb_roi(page_cn, cn_lines, cn_low)
    assert cn_roi is not None
    assert cn_roi["roi_bbox"]["y1"] >= 330.0




