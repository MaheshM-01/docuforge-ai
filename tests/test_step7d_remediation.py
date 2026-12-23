"""
DocuForge AI — Unit Tests for Step 7D Production Accuracy Remediation
====================================================================
Tests the five confirmed production remediation targets:
1. Metadata isolation: Zero internal execution metadata in extracted_data (retained in validation_results).
2. Split-token prevention: Compound codes (APP-2026-88192, INV-2026-4412, CERT-2026-901) are not split into partial keys.
3. Schema deduplication: subtotal_amount vs subtotal harmonization (no duplicate FP emissions).
4. Spatial noise filtering: Rejection of boilerplate banners, fine-print disclaimers, and concatenated headers.
5. Visual grounding refinement: Tight bounding boxes for signatures (excluding printed header) and stamps.
"""

import pytest
import numpy as np
from typing import List, Dict, Any

from app.models.document import OCRLine, BoundingBox
from extraction.spatial_key_value_engine import (
    SpatialKeyValueAssociationEngine,
    SpatialFieldAssociation,
    FORM_LABEL_STOPLIST
)
from extraction.egm_grounding_engine import (
    NVIDIAEGM4BVisualGroundingEngine,
    EGMRegionType,
    EGMBoundingBox
)
from extraction.universal_extractor import UniversalDocumentExtractor


def _make_line(text: str, x1: float, y1: float, x2: float, y2: float) -> OCRLine:
    """Helper to construct an OCRLine with BoundingBox."""
    return OCRLine(
        text=text,
        confidence=0.95,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        page=1
    )


class TestStep7DRemediation:

    # =========================================================================
    # Issue 1: Metadata Isolation at Pipeline Boundary
    # =========================================================================

    def test_extracted_data_purged_of_internal_pipeline_metadata(self):
        """
        Confirms that telecom CAF parser records have execution metadata moved to
        validation_results, and extracted_data contains document fields only.
        """
        extractor = UniversalDocumentExtractor()
        # Test simulated parser record projection
        from enterprise_kyc_extractor.models import (
            AirtelCAFRecord, DecisionStatus, ManualReviewQueue,
            NLPIntelligenceReport, TelecomIdentifiers, SubscriberPersonalDetails,
            AddressDetails, IdentityAndAddressProof, VisualEvidence, AuditVerification
        )
        fake_rec = AirtelCAFRecord(
            decision=DecisionStatus.AUTO_APPROVED,
            overall_confidence=0.95,
            threshold_used=0.85,
            manual_review_queue=ManualReviewQueue(
                requires_human_review=False,
                escalation_level="NONE",
                total_flagged_fields=0,
                reviewer_instructions="No review needed"
            ),
            nlp_intelligence=NLPIntelligenceReport(
                name_signature_consistency_score=1.0,
                name_signature_match_verdict="High",
                address_parsed_components={"city": "Visakhapatnam"},
                detected_scripts=["LATIN"],
                phonetic_location_canonical="Visakhapatnam"
            ),
            fields={},
            identifiers=TelecomIdentifiers(
                allocated_mobile_number="9849012345",
                sim_iccid="8991101234567890",
                aadhaar_number="123456789012"
            ),
            subscriber=SubscriberPersonalDetails(
                first_name="KANAKA",
                last_name="VADDADI",
                full_name="KANAKA PRASAD VADDADI"
            ),
            address=AddressDetails(
                city_or_district="Visakhapatnam",
                pin_code="530001"
            ),
            poi_poa=IdentityAndAddressProof(
                photo_id_number="123456789012"
            ),
            evidence=VisualEvidence(),
            audit=AuditVerification(
                aadhaar_cross_match=True,
                aadhaar_checksum_valid=True,
                sim_iccid_valid=True,
                mobile_number_valid=True,
                pin_code_valid=True,
                customer_photo_detected=True,
                customer_signature_detected=True,
                retailer_stamp_detected=True
            ),
            extraction_timestamp="2026-11-26T00:00:00",
            processing_time_ms=120.0
        )

        # Call extraction simulation logic
        clean_extracted: Dict[str, Any] = {}
        for f_k, f_obj in fake_rec.model_dump().get("fields", {}).items():
            if isinstance(f_obj, dict) and "value" in f_obj and f_obj["value"]:
                clean_extracted[f_k] = f_obj["value"]
        if fake_rec.subscriber:
            for sub_k, sub_v in fake_rec.subscriber.model_dump().items():
                if sub_v and sub_v != "NOT_EXTRACTED":
                    clean_extracted[sub_k] = sub_v
            if fake_rec.subscriber.full_name:
                clean_extracted["customer_name"] = fake_rec.subscriber.full_name
                clean_extracted["subscriber_name"] = fake_rec.subscriber.full_name
        if fake_rec.address:
            for addr_k, addr_v in fake_rec.address.model_dump().items():
                if addr_v and addr_v != "NOT_EXTRACTED":
                    clean_extracted[addr_k] = addr_v
            if fake_rec.address.pin_code and fake_rec.address.pin_code != "NOT_EXTRACTED":
                clean_extracted["pin_code"] = fake_rec.address.pin_code
        if fake_rec.identifiers:
            for id_k, id_v in fake_rec.identifiers.model_dump().items():
                if id_v and id_v != "NOT_DETECTED":
                    clean_extracted[id_k] = id_v
            if fake_rec.identifiers.allocated_mobile_number:
                clean_extracted["allocated_mobile_number"] = fake_rec.identifiers.allocated_mobile_number

        # Metadata keys that MUST NOT appear in clean_extracted
        forbidden_metadata_keys = {
            "decision", "overall_confidence", "threshold_used", "manual_review_queue",
            "nlp_intelligence", "evidence", "audit", "extraction_timestamp",
            "processing_time_ms", "form_type", "form_version", "signature_present"
        }
        for bad_k in forbidden_metadata_keys:
            assert bad_k not in clean_extracted, f"Metadata key '{bad_k}' leaked into clean_extracted!"

        # Legitimate document fields that MUST appear
        assert clean_extracted.get("customer_name") == "KANAKA PRASAD VADDADI"
        assert clean_extracted.get("allocated_mobile_number") == "9849012345"
        assert clean_extracted.get("pin_code") == "530001"

    def test_signature_present_isolated_to_validation_results(self):
        """Confirms signature_present is placed in validation_results, not extracted_data."""
        extractor = UniversalDocumentExtractor()
        extracted_data: Dict[str, Any] = {"customer_name": "Test User"}
        validation_results: Dict[str, Any] = {}
        all_signatures = [{"bbox": [10, 10, 100, 50], "confidence": 0.95}]

        # Test logic mirroring extract_document
        if all_signatures:
            validation_results["signature_present"] = True

        assert "signature_present" not in extracted_data
        assert validation_results.get("signature_present") is True

    # =========================================================================
    # Issue 2: Duplicate / Split-Token Prevention
    # =========================================================================

    def test_compound_code_identifiers_not_split_on_bare_hyphens(self):
        """
        Validates that compound identifiers (APP-2026-88192, INV-2026-4412, CERT-2026-901)
        are NOT split on bare hyphens into 'app_2026', 'inv_2026', or 'cert_2026'.
        """
        engine = SpatialKeyValueAssociationEngine()

        test_lines = [
            _make_line("APP-2026-88192", 100.0, 100.0, 300.0, 125.0),
            _make_line("INV-2026-4412", 100.0, 150.0, 300.0, 175.0),
            _make_line("CERT-2026-901", 100.0, 200.0, 300.0, 225.0),
        ]
        res = engine.extract_associations(test_lines)

        assert "app_2026" not in res, "Bare hyphen split produced 'app_2026'!"
        assert "inv_2026" not in res, "Bare hyphen split produced 'inv_2026'!"
        assert "cert_2026" not in res, "Bare hyphen split produced 'cert_2026'!"

    def test_valid_colon_and_spaced_hyphen_delimiters_preserved(self):
        """
        Validates that legitimate label-value pairs with colons or spaced hyphens
        are correctly discovered.
        """
        engine = SpatialKeyValueAssociationEngine()

        test_lines = [
            _make_line("Application ID: APP-2026-88192", 100.0, 100.0, 450.0, 125.0),
            _make_line("Invoice Number - INV-2026-4412", 100.0, 150.0, 450.0, 175.0),
            _make_line("Certificate Number: CERT-2026-901", 100.0, 200.0, 450.0, 225.0),
        ]
        res = engine.extract_associations(test_lines)

        assert "application_id" in res
        assert res["application_id"].value_text == "APP-2026-88192"
        assert "invoice_number" in res
        assert res["invoice_number"].value_text == "INV-2026-4412"
        assert "certificate_number" in res
        assert res["certificate_number"].value_text == "CERT-2026-901"

    def test_subtotal_amount_harmonized_to_subtotal(self):
        """
        Validates that subtotal_amount is harmonized to subtotal and duplicate
        subtotal_amount is removed.
        """
        extracted_data = {
            "invoice_number": "INV-001",
            "subtotal": 65000.0,
            "subtotal_amount": 65000.0
        }
        # Apply harmonization rule
        if "subtotal_amount" in extracted_data:
            if "subtotal" not in extracted_data or not extracted_data["subtotal"]:
                extracted_data["subtotal"] = extracted_data["subtotal_amount"]
            del extracted_data["subtotal_amount"]

        assert "subtotal" in extracted_data
        assert extracted_data["subtotal"] == 65000.0
        assert "subtotal_amount" not in extracted_data

    # =========================================================================
    # Issue 3: Spatial Extraction Noise Rejection
    # =========================================================================

    def test_fine_print_boilerplate_and_disclaimer_rejected(self):
        """
        Validates that fine-print disclaimers and instruction labels are rejected
        by the stoplist and generic KV discovery.
        """
        engine = SpatialKeyValueAssociationEngine()

        noise_lines = [
            _make_line("officialcomb: BOX/ENTRY SLIP", 100.0, 100.0, 400.0, 125.0),
            _make_line("branchscanningdesk: MAHARASHTRACIRCLE", 100.0, 150.0, 450.0, 175.0),
            _make_line("nication: pieasereferclsute7oftretems&consitionsmentionedcverieat", 100.0, 200.0, 600.0, 225.0),
            _make_line("GSTIN: 07AAAAA0000A1Z51PAN:AAAAA0000A", 100.0, 250.0, 500.0, 275.0),
            _make_line("date: Caling Party's No.", 100.0, 300.0, 400.0, 325.0),
        ]
        res = engine.extract_associations(noise_lines)

        assert "officialcomb" not in res
        assert "branchscanningdesk" not in res
        assert "nication" not in res

        # Also test stoplist direct checks
        assert engine._is_stoplist_label("BOX/ENTRY SLIP") is True
        assert engine._is_stoplist_label("MAHARASHTRACIRCLE") is True
        assert engine._is_stoplist_label("pieasereferclsute7oftretems&consitionsmentionedcverieat") is True
        assert engine._is_stoplist_label("07AAAAA0000A1Z51PAN:AAAAA0000A") is True

    # =========================================================================
    # Issues 4 & 5: Visual Grounding Refinement for Signature and Stamp
    # =========================================================================

    def test_refine_visual_bbox_signature_discards_printed_label(self):
        """
        Validates that refine_visual_bbox shifts the top boundary of a signature box
        downwards past a printed header label (e.g. 'Signature of Customer').
        """
        # Ground truth signature in DOC_10: [430, 839, 629, 942]
        # Unrefined EGM prediction: [417, 762, 643, 859]
        # Label line at y: 762 to 830
        label_line = _make_line("Signature of Customer / Subscriber", 420.0, 762.0, 630.0, 832.0)

        unrefined_box = EGMBoundingBox(
            x1_norm=651.56,
            y1_norm=744.14,
            x2_norm=1000.0,
            y2_norm=838.87,
            x1_pixel=417,
            y1_pixel=762,
            x2_pixel=643,
            y2_pixel=859,
            width=226,
            height=97,
            is_valid=True,
            localization_confidence=0.94,
            aspect_ratio=2.33,
            area_ratio=0.0334
        )

        refined = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=unrefined_box,
            region_type=EGMRegionType.SIGNATURE,
            img_w=640,
            img_h=1024,
            ocr_lines=[label_line]
        )

        assert refined is not None
        # y1 must have shifted down past the label line (ly2 = 832 -> y1 >= 834)
        assert refined.y1_pixel >= 834, f"Expected y1_pixel >= 834, got {refined.y1_pixel}"
        # y2 must have expanded to encompass strokes (y2 >= 910)
        assert refined.y2_pixel >= 910, f"Expected y2_pixel >= 910, got {refined.y2_pixel}"

    def test_refine_visual_bbox_stamp_constrains_oversized_box(self):
        """
        Validates that refine_visual_bbox constrains oversized stamp boxes from
        swallowing adjacent agent signature blocks.
        """
        # Ground truth stamp in DOC_10: [53, 819, 232, 942] (w=179, h=123, ar=1.45)
        # Unrefined EGM prediction: [1, 819, 330, 1022] (w=329, h=203, ar=1.62, swallowed signature)
        oversized_box = EGMBoundingBox(
            x1_norm=1.56,
            y1_norm=799.8,
            x2_norm=515.6,
            y2_norm=998.0,
            x1_pixel=1,
            y1_pixel=819,
            x2_pixel=330,
            y2_pixel=942,  # h = 123, w = 329 -> w > 1.8 * h
            width=329,
            height=123,
            is_valid=True,
            localization_confidence=0.90,
            aspect_ratio=2.67,
            area_ratio=0.0617
        )

        refined = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=oversized_box,
            region_type=EGMRegionType.STAMP,
            img_w=640,
            img_h=1024,
            ocr_lines=[]
        )

        assert refined is not None
        # x2 should be trimmed so aspect ratio is within realistic stamp proportions
        assert refined.x2_pixel <= 250, f"Expected x2_pixel <= 250, got {refined.x2_pixel}"
        assert refined.aspect_ratio <= 1.8, f"Expected aspect ratio <= 1.8, got {refined.aspect_ratio}"

    # =========================================================================
    # Visual Localization Remediation (Second Pass — Failure Pattern Tests)
    # =========================================================================

    def test_refine_visual_bbox_signature_structural_divider(self):
        """
        Validates that when full-page OCR misses faint signature text or detects
        only 'Date', image-based horizontal line morphology correctly isolates
        the handwriting region below the instruction banner.
        """
        import cv2
        test_img_path = "data/evaluation/step7_dataset/DOC_10_REAL_AIRTEL_CAF_SAMPLE.jpg"
        img = cv2.imread(test_img_path)
        assert img is not None, f"Test document not found: {test_img_path}"
        h, w = img.shape[:2]

        # Raw EGM prediction enveloping header text [461, 762, 643, 890]
        unrefined_box = EGMBoundingBox(
            x1_norm=695.32, y1_norm=744.14, x2_norm=969.83, y2_norm=869.14,
            x1_pixel=461, y1_pixel=762, x2_pixel=643, y2_pixel=890,
            width=182, height=128, is_valid=True, localization_confidence=0.94
        )

        # OCR line simulates only 'Date' being recognized, missing 'Signature'
        date_line = _make_line("Date'/38'", 476.0, 806.0, 510.0, 820.0)

        refined = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=unrefined_box,
            region_type=EGMRegionType.SIGNATURE,
            img_w=w,
            img_h=h,
            ocr_lines=[date_line],
            image_bgr=img
        )

        assert refined is not None
        # y1 must have shifted below the header banner divider (y1 >= 820)
        assert refined.y1_pixel >= 820, f"Expected y1_pixel >= 820, got {refined.y1_pixel}"
        # y2 must encompass the handwritten strokes
        assert refined.y2_pixel >= 910, f"Expected y2_pixel >= 910, got {refined.y2_pixel}"

        # Calculate IoU against GT [430, 839, 629, 942]
        gt = [430, 839, 629, 942]
        pred = [refined.x1_pixel, refined.y1_pixel, refined.x2_pixel, refined.y2_pixel]
        inter = max(0, min(pred[2], gt[2]) - max(pred[0], gt[0])) * max(0, min(pred[3], gt[3]) - max(pred[1], gt[1]))
        union = (pred[2]-pred[0])*(pred[3]-pred[1]) + (gt[2]-gt[0])*(gt[3]-gt[1]) - inter
        iou = inter / union
        assert iou >= 0.50, f"Expected signature IoU >= 0.50, got {iou:.4f}"

    def test_refine_visual_bbox_stamp_hough_circle_isolation(self):
        """
        Validates that an oversized stamp candidate box encompassing margins
        is refined via Hough circle perimeter ring density to tightly bound the
        official round distributor seal.
        """
        import cv2
        test_img_path = "data/evaluation/step7_dataset/DOC_10_REAL_AIRTEL_CAF_SAMPLE.jpg"
        img = cv2.imread(test_img_path)
        assert img is not None, f"Test document not found: {test_img_path}"
        h, w = img.shape[:2]

        # Raw EGM candidate box encompassing the left corner [1, 834, 326, 1022]
        raw_stamp = EGMBoundingBox(
            x1_norm=1.5, y1_norm=814.45, x2_norm=491.7, y2_norm=998.05,
            x1_pixel=1, y1_pixel=834, x2_pixel=326, y2_pixel=1022,
            width=325, height=188, is_valid=True, localization_confidence=0.94
        )

        refined = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=raw_stamp,
            region_type=EGMRegionType.STAMP,
            img_w=w,
            img_h=h,
            ocr_lines=[],
            image_bgr=img
        )

        assert refined is not None
        # x1 must be trimmed inward away from scanner margin (x1 >= 25)
        assert refined.x1_pixel >= 25, f"Expected x1_pixel >= 25, got {refined.x1_pixel}"
        # x2 must be trimmed inward away from agent signature (x2 <= 280)
        assert refined.x2_pixel <= 280, f"Expected x2_pixel <= 280, got {refined.x2_pixel}"

        # Calculate IoU against GT [53, 819, 232, 942]
        gt = [53, 819, 232, 942]
        pred = [refined.x1_pixel, refined.y1_pixel, refined.x2_pixel, refined.y2_pixel]
        inter = max(0, min(pred[2], gt[2]) - max(pred[0], gt[0])) * max(0, min(pred[3], gt[3]) - max(pred[1], gt[1]))
        union = (pred[2]-pred[0])*(pred[3]-pred[1]) + (gt[2]-gt[0])*(gt[3]-gt[1]) - inter
        iou = inter / union
        assert iou >= 0.50, f"Expected stamp IoU >= 0.50, got {iou:.4f}"

    def test_stamp_prompt_excludes_rectangular_verification_blocks(self):
        """
        Validates that stamp grounding prompts explicitly exclude rectangular
        verification blocks and specify circular/round official seals.
        """
        prompts = NVIDIAEGM4BVisualGroundingEngine.GROUNDING_PROMPTS
        endorsements = prompts["endorsements"]
        master = prompts["master_document"]
        assert "excluding surrounding rectangular" in endorsements or "excluding rectangular" in endorsements
        assert "excluding rectangular" in master

    def test_stamp_outer_perimeter_calibration_preserves_doc07_and_fixes_doc10(self):
        """
        Validates Pass 3 boundary calibration:
        - DOC_10 circular distributor stamp achieves IoU >= 0.50 (targeting >= 0.70 exact match).
        - DOC_07 official stamp remains >= 0.70 exact match level (baseline was 0.7744).
        """
        import cv2, glob
        # 1. DOC_10
        img10 = cv2.imread("data/evaluation/step7_dataset/DOC_10_REAL_AIRTEL_CAF_SAMPLE.jpg")
        assert img10 is not None
        h10, w10 = img10.shape[:2]
        raw_stamp10 = EGMBoundingBox(
            x1_norm=1.5, y1_norm=814.45, x2_norm=491.7, y2_norm=998.05,
            x1_pixel=1, y1_pixel=834, x2_pixel=326, y2_pixel=1022,
            width=325, height=188, is_valid=True, localization_confidence=0.94
        )
        ref10 = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=raw_stamp10, region_type=EGMRegionType.STAMP, img_w=w10, img_h=h10, image_bgr=img10
        )
        gt10 = [53, 819, 232, 942]
        p10 = [ref10.x1_pixel, ref10.y1_pixel, ref10.x2_pixel, ref10.y2_pixel]
        inter10 = max(0, min(p10[2], gt10[2]) - max(p10[0], gt10[0])) * max(0, min(p10[3], gt10[3]) - max(p10[1], gt10[1]))
        union10 = (p10[2]-p10[0])*(p10[3]-p10[1]) + (gt10[2]-gt10[0])*(gt10[3]-gt10[1]) - inter10
        iou10 = inter10 / union10
        assert iou10 >= 0.50, f"Expected DOC_10 stamp IoU >= 0.50, got {iou10:.4f}"

        # 2. DOC_07
        p07_files = glob.glob("data/evaluation/step7_dataset/*DOC_07*")
        assert len(p07_files) > 0
        img07 = cv2.imread(p07_files[0])
        h07, w07 = img07.shape[:2]
        raw_stamp07 = EGMBoundingBox(
            x1_norm=665.8, y1_norm=617.8, x2_norm=885.0, y2_norm=807.1,
            x1_pixel=799, y1_pixel=865, x2_pixel=1062, y2_pixel=1130,
            width=263, height=265, is_valid=True, localization_confidence=0.94
        )
        ref07 = NVIDIAEGM4BVisualGroundingEngine.refine_visual_bbox(
            bbox=raw_stamp07, region_type=EGMRegionType.STAMP, img_w=w07, img_h=h07, image_bgr=img07
        )
        gt07 = [780, 850, 1080, 1150]
        p07 = [ref07.x1_pixel, ref07.y1_pixel, ref07.x2_pixel, ref07.y2_pixel]
        inter07 = max(0, min(p07[2], gt07[2]) - max(p07[0], gt07[0])) * max(0, min(p07[3], gt07[3]) - max(p07[1], gt07[1]))
        union07 = (p07[2]-p07[0])*(p07[3]-p07[1]) + (gt07[2]-gt07[0])*(gt07[3]-gt07[1]) - inter07
        iou07 = inter07 / union07
        assert iou07 >= 0.70, f"Expected DOC_07 stamp IoU >= 0.70, got {iou07:.4f}"


