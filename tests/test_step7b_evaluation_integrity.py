"""
DocuForge AI — Step 7B Evaluation Integrity Test Suite
======================================================
Tests and validates all 6 evaluation integrity remediations:
1. Normalized CER, WER, and exact_match preserving word boundaries.
2. Genuine text field bounding boxes from spatial associations and field evidence.
3. Removal of synthetic confidence defaults and provenance tracking.
4. Independent visual localization vs downstream detector confirmation (DOC_07 scenario).
5. One-to-one prediction matching and valid TP/FP/FN accounting.
6. Zero ground-truth leakage and provenance verification.
"""

import pytest
from typing import Dict, Any, List

from scripts.evaluate_step7_accuracy import (
    normalize_text,
    compute_exact_match,
    calculate_cer,
    calculate_wer,
    compute_iou,
    extract_box_coords,
    evaluate_visual_region,
    evaluate_text_field,
    identify_extra_predictions,
    INTERNAL_METADATA_KEYS,
    compute_classification_metrics,
    compute_association_metrics,
    evaluate_acceptance_verdict,
    ACCEPTANCE_THRESHOLDS
)


class TestStep7BEvaluationIntegrity:
    """Rigorous unit tests for Step 7B evaluation integrity fixes."""

    # -------------------------------------------------------------------------
    # Issue 1: Correct CER, WER, and Exact Match
    # -------------------------------------------------------------------------
    def test_priya_sundaram_vs_priyasundaram(self):
        """Verifies PRIYA SUNDARAM vs PRIYASUNDARAM produces exact_match=False, CER > 0, and WER=1.0."""
        ref = "PRIYA SUNDARAM"
        hyp = "PRIYASUNDARAM"

        exact = compute_exact_match(ref, hyp)
        cer = calculate_cer(ref, hyp)
        wer = calculate_wer(ref, hyp)

        assert exact is False, "Exact match must be False when meaningful word boundary space is omitted"
        assert cer > 0.0, f"CER must penalize missing space (got {cer})"
        assert cer == round(1.0 / 14.0, 4), f"Expected CER=1/14 (0.0714), got {cer}"
        assert wer == 1.0, f"Expected WER=1.0, got {wer}"

    def test_kolkata_commerce_ventures_concatenation(self):
        """Verifies KOLKATA COMMERCE VENTURES vs KOLKATACOMMERCEVENTURES produces exact_match=False and CER > 0."""
        ref = "KOLKATA COMMERCE VENTURES"
        hyp = "KOLKATACOMMERCEVENTURES"

        exact = compute_exact_match(ref, hyp)
        cer = calculate_cer(ref, hyp)
        wer = calculate_wer(ref, hyp)

        assert exact is False
        assert cer > 0.0
        assert cer == round(2.0 / 25.0, 4), f"Expected CER=2/25 (0.0800), got {cer}"
        assert wer == 1.0

    def test_case_insensitivity_with_identical_words(self):
        """Verifies case insensitivity preserves exact match when words and spaces match."""
        ref = "Ananya Sharma"
        hyp = "ANANYA SHARMA"

        exact = compute_exact_match(ref, hyp)
        cer = calculate_cer(ref, hyp)
        wer = calculate_wer(ref, hyp)

        assert exact is True
        assert cer == 0.0
        assert wer == 0.0

    def test_repeated_and_surrounding_whitespace_normalization(self):
        """Verifies that multiple internal spaces and surrounding whitespace normalize cleanly without deleting spaces."""
        ref = "  APP-2026-88192  "
        hyp = "APP-2026-88192"
        assert compute_exact_match(ref, hyp) is True
        assert calculate_cer(ref, hyp) == 0.0
        assert calculate_wer(ref, hyp) == 0.0

        ref_multi = "John   Doe"
        hyp_norm = "John Doe"
        assert compute_exact_match(ref_multi, hyp_norm) is True
        assert calculate_cer(ref_multi, hyp_norm) == 0.0
        assert calculate_wer(ref_multi, hyp_norm) == 0.0

    def test_empty_string_handling(self):
        """Verifies safe handling of empty reference and hypothesis strings."""
        assert compute_exact_match("", "") is True
        assert calculate_cer("", "") == 0.0
        assert calculate_wer("", "") == 0.0

        assert compute_exact_match("ABC", "") is False
        assert calculate_cer("ABC", "") == 1.0
        assert calculate_wer("ABC", "") == 1.0

        assert compute_exact_match("", "ABC") is False
        assert calculate_cer("", "ABC") == 1.0
        assert calculate_wer("", "ABC") == 1.0

    # -------------------------------------------------------------------------
    # Issue 2: Restore Genuine Text Field Bounding Boxes
    # -------------------------------------------------------------------------
    def test_text_field_restores_genuine_value_bbox_from_spatial_assoc(self):
        """Verifies that evaluate_text_field attaches genuine value_bbox from spatial_assoc."""
        f_gt = {
            "expected_value": "APP-2026-88192",
            "is_visual_region": False,
            "pixel_xyxy": [400, 204, 1100, 244]
        }
        extracted_data = {"application_id": "APP-2026-88192"}
        spatial_assoc = {
            "application_id": {
                "field_name": "application_id",
                "label_text": "Application ID:",
                "value_text": "APP-2026-88192",
                "value_bbox": {"x1": 405.0, "y1": 206.0, "x2": 650.0, "y2": 240.0},
                "page_number": 1,
                "confidence": 0.942
            }
        }

        res = evaluate_text_field(
            field_name="application_id",
            gt_info=f_gt,
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc
        )

        assert res["predicted_box"] == [405.0, 206.0, 650.0, 240.0], "Must attach genuine prediction box"
        assert res["source_bbox"] == [405.0, 206.0, 650.0, 240.0]
        assert res["page_number"] == 1
        assert res["source_text"] == "Application ID:: APP-2026-88192"
        assert res["confidence"] == 0.942
        assert res["confidence_source"] == "spatial_key_value_engine"

    def test_text_field_synonym_spatial_association(self):
        """Verifies that genuine bbox is resolved through canonical synonyms (e.g. cardholder_name -> subscriber_name)."""
        f_gt = {
            "expected_value": "PRIYA SUNDARAM",
            "is_visual_region": False,
            "pixel_xyxy": [310, 156, 650, 188]
        }
        extracted_data = {"cardholder_name": "PRIYA SUNDARAM"}
        spatial_assoc = {
            "subscriber_name": {
                "field_name": "subscriber_name",
                "label_text": "Subscriber Name",
                "value_text": "PRIYA SUNDARAM",
                "value_bbox": {"x1": 312.0, "y1": 158.0, "x2": 648.0, "y2": 186.0},
                "page_number": 1,
                "confidence": 0.915
            }
        }

        res = evaluate_text_field(
            field_name="cardholder_name",
            gt_info=f_gt,
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc
        )

        assert res["predicted_box"] == [312.0, 158.0, 648.0, 186.0]
        assert res["confidence"] == 0.915
        assert "synonym: subscriber_name" in res["confidence_source"]

    def test_text_field_preserves_none_when_no_spatial_box_exists(self):
        """Verifies that predicted_box remains None without fabricating coordinates when no spatial association exists."""
        f_gt = {
            "expected_value": "DELHI",
            "is_visual_region": False,
            "pixel_xyxy": [100, 200, 300, 250]
        }
        extracted_data = {"city": "DELHI"}

        res = evaluate_text_field(
            field_name="city",
            gt_info=f_gt,
            extracted_data=extracted_data,
            spatial_assoc={},
            field_evidence={}
        )

        assert res["extracted_value"] == "DELHI"
        assert res["predicted_box"] is None, "Must not fabricate coordinates"
        assert res["confidence"] is None, "Must not use evaluator confidence default (0.98/0.99)"
        assert res["confidence_source"] is None

    # -------------------------------------------------------------------------
    # Issue 3: Remove Synthetic Text Confidence Defaults
    # -------------------------------------------------------------------------
    def test_removal_of_synthetic_confidence_defaults(self):
        """Verifies that evaluator never assigns hardcoded 0.98 or 0.99 defaults."""
        f_gt = {"expected_value": "12345", "is_visual_region": False}
        extracted_data = {
            "fields": {"test_field": {"value": "12345"}},
            "test_field": "12345"
        }

        res = evaluate_text_field(
            field_name="test_field",
            gt_info=f_gt,
            extracted_data=extracted_data,
            spatial_assoc={},
            field_evidence={}
        )

        assert res["confidence"] is None, f"Expected None, got {res['confidence']} (evaluator defaults must be removed)"
        assert res["confidence_source"] is None

    # -------------------------------------------------------------------------
    # Issue 4: Separate Visual Localization from Detector Confirmation (DOC_07 Scenario)
    # -------------------------------------------------------------------------
    def test_visual_localization_vs_detector_confirmation_doc07_scenario(self):
        """
        Validates DOC_07 official_stamp scenario: EGM produced accurate localization (IoU=0.7744),
        but downstream HSV stamp detector was unconfirmed.
        Ensures valid localization is preserved and not erased, while reporting detector unconfirmed.
        """
        gt_box = [780.0, 850.0, 1080.0, 1150.0]
        pred_box = [799.0, 865.0, 1062.0, 1130.0]
        expected_iou = compute_iou(pred_box, gt_box)  # ~0.7744

        f_gt = {
            "expected_value": "STAMP_DETECTED",
            "is_visual_region": True,
            "pixel_xyxy": gt_box
        }
        egm_fields = [
            {
                "field_name": "official_stamp",
                "region_type": "stamp",
                "bbox": {"pixel": {"x1": 799.0, "y1": 865.0, "x2": 1062.0, "y2": 1130.0}},
                "confidence": 0.94,
                "extracted_value": {"stamps_found": 0, "detected": False},
                "target_engine": "stamp_detector"
            }
        ]

        # Under localization acceptance policy (evaluating visual grounding accuracy)
        res = evaluate_visual_region(
            field_name="official_stamp",
            gt_info=f_gt,
            egm_fields=egm_fields,
            acceptance_policy="localization"
        )

        assert res["predicted_box"] == pred_box
        assert res["iou"] == expected_iou
        assert res["localization"]["status"] == "PASS", "EGM localization must pass with IoU 0.7744"
        assert res["localization"]["exact"] is True, "Exact localization (IoU >= 0.70) must be True"
        assert res["detector_confirmation"]["status"] == "UNCONFIRMED", "Downstream detector failure must be recorded"
        assert res["detected"] is False, "Must not claim stamp was positively classified"
        assert res["status"] == "PASS", "Valid localization must not be erased"
        assert res["extracted_value"] == "LOCALIZED_ONLY"
        assert "Downstream detector unconfirmed" in res["rejection_reason"]

        # Under strict composite policy
        res_strict = evaluate_visual_region(
            field_name="official_stamp",
            gt_info=f_gt,
            egm_fields=egm_fields,
            acceptance_policy="strict"
        )
        assert res_strict["status"] == "FAIL", "Strict composite policy requires downstream confirmation"

    # -------------------------------------------------------------------------
    # Issue 5: One-to-One Prediction Matching and Valid TP/FP/FN Accounting
    # -------------------------------------------------------------------------
    def test_one_to_one_visual_prediction_matching(self):
        """Validates that a single EGM prediction cannot match multiple ground-truth fields."""
        consumed = set()
        gt_box1 = [100.0, 100.0, 200.0, 200.0]
        gt_box2 = [105.0, 105.0, 205.0, 205.0]

        egm_fields = [
            {
                "field_name": "official_stamp",
                "region_type": "stamp",
                "bbox": {"pixel": {"x1": 100.0, "y1": 100.0, "x2": 200.0, "y2": 200.0}},
                "extracted_value": {"detected": True, "stamps_found": 1}
            }
        ]

        # First ground truth field matches prediction 0
        res1 = evaluate_visual_region(
            field_name="official_stamp",
            gt_info={"expected_value": "STAMP_1", "pixel_xyxy": gt_box1},
            egm_fields=egm_fields,
            consumed_indices=consumed
        )
        assert res1["status"] == "PASS"
        assert 0 in consumed

        # Second ground truth field cannot reuse prediction 0; must report missing
        res2 = evaluate_visual_region(
            field_name="official_stamp",
            gt_info={"expected_value": "STAMP_2", "pixel_xyxy": gt_box2},
            egm_fields=egm_fields,
            consumed_indices=consumed
        )
        assert res2["status"] == "FAIL"
        assert res2["is_missing"] is True
        assert res2["predicted_box"] is None

    def test_page_viability_vs_accuracy_naming(self):
        """Verifies that page threshold metric is documented as viability rate, not 100% extraction accuracy."""
        thresh_viability = ACCEPTANCE_THRESHOLDS["page_viability_rate_pct"]
        assert "Page Viability Rate" in thresh_viability["description"]
        assert "does not represent 100% extraction accuracy" in thresh_viability["description"]

    # -------------------------------------------------------------------------
    # Issue 1 (Extended): Text One-to-One Matching Unit Tests
    # -------------------------------------------------------------------------
    def test_one_to_one_text_prediction_matching_synonyms(self):
        """
        Validates that a single extracted text field cannot satisfy multiple distinct ground-truth fields
        even when one field matches via a canonical synonym.
        """
        consumed = set()
        extracted_data = {
            "subscriber_name": "PRIYA SUNDARAM"
        }
        spatial_assoc = {
            "subscriber_name": {
                "field_name": "subscriber_name",
                "label_text": "Subscriber Name",
                "value_text": "PRIYA SUNDARAM",
                "value_bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 230},
                "page_number": 1,
                "confidence": 0.95
            }
        }

        # First GT field: subscriber_name
        gt_field1 = {"expected_value": "PRIYA SUNDARAM", "pixel_xyxy": [100, 200, 300, 230]}
        res1 = evaluate_text_field(
            field_name="subscriber_name",
            gt_info=gt_field1,
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc,
            consumed_sources=consumed
        )
        assert res1["status"] == "PASS"
        assert res1["extracted_value"] == "PRIYA SUNDARAM"
        assert res1["matched_source_key"] == "subscriber_name"
        assert "subscriber_name" in consumed

        # Second GT field: cardholder_name (has canonical synonym subscriber_name)
        gt_field2 = {"expected_value": "ANANYA SHARMA", "pixel_xyxy": [100, 300, 300, 330]}
        res2 = evaluate_text_field(
            field_name="cardholder_name",
            gt_info=gt_field2,
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc,
            consumed_sources=consumed
        )
        # Because subscriber_name is already consumed, cardholder_name cannot reuse it!
        assert res2["status"] == "FAIL"
        assert res2["is_missing"] is True
        assert res2["extracted_value"] == ""
        assert res2["matched_source_key"] is None

    def test_one_to_one_text_prediction_distinct_fields_both_match(self):
        """Validates that distinct predictions correctly satisfy distinct ground-truth fields."""
        consumed = set()
        extracted_data = {
            "subscriber_name": "PRIYA SUNDARAM",
            "date_of_birth": "15/08/1990"
        }
        spatial_assoc = {
            "subscriber_name": {
                "value_text": "PRIYA SUNDARAM",
                "value_bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 230}
            },
            "date_of_birth": {
                "value_text": "15/08/1990",
                "value_bbox": {"x1": 100, "y1": 250, "x2": 300, "y2": 280}
            }
        }

        res1 = evaluate_text_field(
            field_name="subscriber_name",
            gt_info={"expected_value": "PRIYA SUNDARAM"},
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc,
            consumed_sources=consumed
        )
        assert res1["status"] == "PASS"
        assert "subscriber_name" in consumed

        res2 = evaluate_text_field(
            field_name="date_of_birth",
            gt_info={"expected_value": "15/08/1990"},
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc,
            consumed_sources=consumed
        )
        assert res2["status"] == "PASS"
        assert "date_of_birth" in consumed
        assert len(consumed) == 2

    # -------------------------------------------------------------------------
    # Issue 2 (Extended): Schema-Aware Extra Prediction Accounting
    # -------------------------------------------------------------------------
    def test_extra_prediction_accounting_genuine_extra_field(self):
        """Verifies that a genuinely distinct extra field outside the schema increments FP."""
        gt_fields = {
            "subscriber_name": {"expected_value": "PRIYA SUNDARAM"}
        }
        consumed_sources = {"subscriber_name"}
        consumed_values = ["PRIYA SUNDARAM"]

        # Pipeline produced an unrequested field: tax_id
        extracted_data = {
            "subscriber_name": "PRIYA SUNDARAM",
            "tax_id": "TAX-998811"
        }
        spatial_assoc = {
            "subscriber_name": {"value_text": "PRIYA SUNDARAM"},
            "tax_id": {"value_text": "TAX-998811"}
        }

        extra_fps = identify_extra_predictions(
            extracted_data=extracted_data,
            spatial_assoc=spatial_assoc,
            gt_fields=gt_fields,
            consumed_sources=consumed_sources,
            consumed_values=consumed_values
        )

        assert len(extra_fps) == 1
        assert extra_fps[0]["field_name"] == "tax_id"
        assert extra_fps[0]["extracted_value"] == "TAX-998811"

    def test_extra_prediction_accounting_filters_internal_metadata(self):
        """Verifies that internal metadata keys (ocr_lines, raw_text, etc.) are NOT counted as extra FP."""
        gt_fields = {"name": {"expected_value": "ALICE"}}
        consumed_sources = {"name"}
        consumed_values = ["ALICE"]

        extracted_data = {
            "name": "ALICE",
            "raw_text": "Full document raw text dump here...",
            "full_text": "Full text copy...",
            "detected_dates": ["2026-01-01"],
            "detected_phone_numbers": ["9876543210"],
            "ocr_lines": ["Line 1", "Line 2"],
            "status": "success",
            "document_type": "telecom_caf",
            "classification_confidence": 0.99,
            "field_evidence": {"name": {"confidence": 0.95}}
        }

        extra_fps = identify_extra_predictions(
            extracted_data=extracted_data,
            spatial_assoc={},
            gt_fields=gt_fields,
            consumed_sources=consumed_sources,
            consumed_values=consumed_values
        )

        assert len(extra_fps) == 0, f"Internal metadata must be excluded from extra predictions (got {extra_fps})"

    def test_extra_prediction_accounting_filters_synonyms_and_duplicate_values(self):
        """
        Verifies that:
        1. An alias/synonym of a consumed field (e.g. cardholder_name when subscriber_name was consumed) is excluded.
        2. A duplicate prediction with identical normalized value as an already consumed prediction is excluded.
        """
        gt_fields = {
            "subscriber_name": {"expected_value": "PRIYA SUNDARAM"}
        }
        consumed_sources = {"subscriber_name"}
        consumed_values = ["PRIYA SUNDARAM"]

        extracted_data = {
            "subscriber_name": "PRIYA SUNDARAM",
            "cardholder_name": "PRIYA SUNDARAM",  # Known canonical synonym with identical value
            "applicant_name_duplicate": "PRIYA SUNDARAM"  # Unknown key, but identical normalized value
        }

        extra_fps = identify_extra_predictions(
            extracted_data=extracted_data,
            spatial_assoc={},
            gt_fields=gt_fields,
            consumed_sources=consumed_sources,
            consumed_values=consumed_values
        )

        assert len(extra_fps) == 0, f"Aliases and identical-value duplicates must not produce FP (got {extra_fps})"

    def test_classification_metrics_mathematical_consistency(self):
        """Verifies Precision, Recall, and F1 mathematical consistency with TP, FP, FN including extra FP."""
        # Suppose TP = 10, FN = 2, FP = 3 (1 from inaccurate field + 2 from extra predictions)
        tp = 10
        fn = 2
        fp = 3

        metrics = compute_classification_metrics(tp=tp, fp=fp, fn=fn)

        expected_precision = round(10.0 / (10.0 + 3.0), 4)  # 10/13 = 0.7692
        expected_recall = round(10.0 / (10.0 + 2.0), 4)     # 10/12 = 0.8333
        expected_f1 = round(2.0 * expected_precision * expected_recall / (expected_precision + expected_recall), 4)

        assert metrics["precision"] == expected_precision
        assert metrics["recall"] == expected_recall
        assert metrics["f1_score"] == expected_f1
        assert metrics["evaluated"] is True

    # -------------------------------------------------------------------------
    # Issue 3 (Extended): Visual Acceptance Policy Metadata
    # -------------------------------------------------------------------------
    def test_acceptance_thresholds_configuration_integrity(self):
        """Verifies that acceptance thresholds and visual policy configuration match required specifications."""
        expected_config = {
            "visual_localization_iou_acceptable": 0.50,
            "visual_localization_iou_exact": 0.70,
            "visual_detector_confirmation_required": False,
            "text_cer_field_acceptable": 0.15,
            "page_viability_field_threshold_pct": 80.0
        }

        # Check visual thresholds against ACCEPTANCE_THRESHOLDS
        assert ACCEPTANCE_THRESHOLDS["visual_region_mean_iou"]["target"] == 0.700
        assert ACCEPTANCE_THRESHOLDS["exact_match_pct"]["target"] == 75.0
        assert ACCEPTANCE_THRESHOLDS["page_viability_rate_pct"]["target"] == 90.0

        # Check that localization policy is explicitly defined
        from scripts.evaluate_step7_accuracy import evaluate_visual_region
        gt = {"expected_value": "PHOTO_1", "is_visual_region": True, "pixel_xyxy": [10, 10, 50, 50]}
        egm = [{"field_name": "photo", "bbox": {"pixel": {"x1": 10, "y1": 10, "x2": 50, "y2": 50}}}]
        res_loc = evaluate_visual_region("photo", gt, egm, acceptance_policy="localization")
        assert res_loc["acceptance_policy"] == "localization"
        assert res_loc["status"] == "PASS"
