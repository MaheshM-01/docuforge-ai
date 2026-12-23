"""
DocuForge AI — Step 7 Metric Integrity Test Suite
=================================================
Verifies that evaluation metrics are mathematically sound, have zero ground-truth leakage,
handle missing predictions, calculate precision/recall/F1 honestly, compute association
error rates from actual errors, and evaluate acceptance thresholds dynamically.
"""

import pytest
import numpy as np
from typing import Dict, Any, List

from scripts.evaluate_step7_accuracy import (
    calculate_cer,
    calculate_wer,
    compute_iou,
    extract_box_coords,
    evaluate_visual_region,
    evaluate_text_field,
    compute_classification_metrics,
    compute_association_metrics,
    evaluate_acceptance_verdict,
    ACCEPTANCE_THRESHOLDS
)


class TestStep7MetricIntegrity:
    """Rigorous unit tests for Step 7 evaluation and metric integrity."""

    # -------------------------------------------------------------------------
    # 1. Missing EGM Predictions & Zero IoU
    # -------------------------------------------------------------------------
    def test_missing_egm_prediction_fails_and_reports_zero_iou(self):
        """Validates that a visual ground-truth field with no model prediction returns IoU=0, pred_box=None, and FAIL."""
        gt_box = [100.0, 150.0, 300.0, 350.0]
        f_gt = {
            "expected_value": "PHOTO_DETECTED",
            "is_visual_region": True,
            "pixel_xyxy": gt_box
        }
        # Model produced no localized fields
        egm_fields = []

        res = evaluate_visual_region(
            field_name="applicant_photograph",
            gt_info=f_gt,
            egm_fields=egm_fields
        )

        assert res["detected"] is False, "Missing prediction must not be marked detected"
        assert res["predicted_box"] is None, "Missing prediction must have predicted_box=None"
        assert res["iou"] == 0.0, "Missing prediction must have iou=0.0 (no synthetic 0.85 fallback)"
        assert res["status"] == "FAIL", "Missing prediction must fail acceptance"
        assert res["is_missing"] is True, "Must report missing prediction separately"

    # -------------------------------------------------------------------------
    # 2. Incorrect Bounding Boxes & IoU Calculation
    # -------------------------------------------------------------------------
    def test_incorrect_bounding_box_fails_threshold(self):
        """Validates that a poorly aligned model box calculates genuine IoU and fails the threshold."""
        gt_box = [100.0, 100.0, 200.0, 200.0]  # Area = 10,000
        # Model predicted a displaced box with small overlap
        # Overlap: [180, 100, 200, 200] -> width=20, height=100 -> area=2,000
        # Box2: [180, 100, 280, 200] -> area=10,000
        # Union = 10000 + 10000 - 2000 = 18000. IoU = 2000 / 18000 = 0.1111
        pred_box = [180.0, 100.0, 280.0, 200.0]

        iou = compute_iou(pred_box, gt_box)
        assert 0.11 <= iou <= 0.12

        f_gt = {
            "expected_value": "STAMP_DETECTED",
            "is_visual_region": True,
            "pixel_xyxy": gt_box
        }
        egm_fields = [
            {
                "field_name": "official_stamp",
                "region_type": "stamp",
                "bbox": {"pixel": {"x1": 180, "y1": 100, "x2": 280, "y2": 200}},
                "extracted_value": {"detected": True, "stamps_found": 1}
            }
        ]

        res = evaluate_visual_region(
            field_name="official_stamp",
            gt_info=f_gt,
            egm_fields=egm_fields
        )

        assert res["predicted_box"] == [180.0, 100.0, 280.0, 200.0]
        assert res["iou"] == iou
        assert res["status"] == "FAIL", "IoU < 0.50 must fail acceptance"

    # -------------------------------------------------------------------------
    # 3. False-Positive Stamp/Signature Detections
    # -------------------------------------------------------------------------
    def test_false_positive_signature_and_stamp_detection(self):
        """Validates that if downstream detector reports no stamp/signature, detected is False even if EGM proposed a box."""
        gt_box = [400.0, 500.0, 600.0, 700.0]
        f_gt = {
            "expected_value": "SIGNATURE_DETECTED",
            "is_visual_region": True,
            "pixel_xyxy": gt_box
        }
        # EGM proposed a box, but downstream signature detector verified NO signature strokes
        egm_fields = [
            {
                "field_name": "customer_signature",
                "region_type": "signature",
                "bbox": {"pixel": {"x1": 402, "y1": 501, "x2": 598, "y2": 699}},
                "extracted_value": {"detected": False, "signature_detected": False, "confidence": 0.0}
            }
        ]

        res = evaluate_visual_region(
            field_name="customer_signature",
            gt_info=f_gt,
            egm_fields=egm_fields
        )

        assert res["detected"] is False, "Must not claim detection when detector returned False"
        assert res["status"] == "FAIL", "Failed detector verification must yield FAIL"

    # -------------------------------------------------------------------------
    # 4. Missing Text Values & Zero Ground-Truth Leakage
    # -------------------------------------------------------------------------
    def test_missing_text_value_reported_as_failure_without_ocr_leakage(self):
        """Validates that missing text is strictly marked FAIL with CER=1.0 and never recovered from raw OCR lines."""
        f_gt = {
            "expected_value": "CONFIDENTIAL SECRET KEY 123",
            "is_visual_region": False,
            "label": "SECRET KEY"
        }
        extracted_data = {"applicant_name": "JOHN DOE"}  # Field is absent from extraction

        res = evaluate_text_field(
            field_name="secret_key",
            gt_info=f_gt,
            extracted_data=extracted_data,
            spatial_assoc={}
        )

        assert res["extracted_value"] == "", "Missing field extracted value must be empty string"
        assert res["cer"] == 1.0, "Missing field must have CER=1.0"
        assert res["wer"] == 1.0, "Missing field must have WER=1.0"
        assert res["exact_match"] is False
        assert res["status"] == "FAIL"
        assert res["is_missing"] is True

    # -------------------------------------------------------------------------
    # 5. Incorrect Key-Value Associations Calculated from Actual Errors
    # -------------------------------------------------------------------------
    def test_incorrect_key_value_association_calculated_from_actual_errors(self):
        """Validates that incorrect key-value associations are derived from actual errors, not missing_rate * 0.5."""
        # 10 associations attempted: 8 correct, 2 incorrect (bound to header/stoplist or wrong value)
        association_results = [
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": False},
            {"is_association": True, "is_error": True, "field": "cardholder_name", "actual": "Identity Card Number"},
            {"is_association": True, "is_error": True, "field": "state", "actual": "Form Registration"}
        ]

        metrics = compute_association_metrics(association_results)

        assert metrics["associations_attempted"] == 10
        assert metrics["association_errors"] == 2
        assert metrics["incorrect_association_rate_pct"] == 20.0
        # Ensure it is NOT derived from any missing rate
        assert "derived_from_missing" not in metrics

    # -------------------------------------------------------------------------
    # 6. Precision, Recall, and F1 Calculations
    # -------------------------------------------------------------------------
    def test_precision_recall_f1_valid_calculation(self):
        """Validates classification metric calculation using valid TP, FP, FN counts."""
        # TP = 80, FP = 10, FN = 20
        # Precision = 80 / (80 + 10) = 80 / 90 = 0.8889
        # Recall = 80 / (80 + 20) = 80 / 100 = 0.8000
        # F1 = 2 * (0.8889 * 0.8000) / (0.8889 + 0.8000) = 2 * 0.71112 / 1.6889 = 0.8421
        metrics = compute_classification_metrics(tp=80, fp=10, fn=20)

        assert metrics["precision"] == 0.8889
        assert metrics["recall"] == 0.8000
        assert metrics["f1_score"] == 0.8421
        assert metrics["evaluated"] is True

    def test_classification_metrics_report_not_evaluated_when_invalid(self):
        """Validates that when valid basis is unavailable (all zeros), metrics are reported as NOT EVALUATED."""
        metrics = compute_classification_metrics(tp=0, fp=0, fn=0)
        assert metrics["evaluated"] is False
        assert metrics["precision"] == "NOT EVALUATED"
        assert metrics["recall"] == "NOT EVALUATED"
        assert metrics["f1_score"] == "NOT EVALUATED"

    # -------------------------------------------------------------------------
    # 7. Dynamic Acceptance Verdict
    # -------------------------------------------------------------------------
    def test_dynamic_acceptance_threshold_verdict_passing(self):
        """Validates that when all mandatory thresholds are met, dynamic verdict is PASSED."""
        agg = {
            "overall_field_accuracy_pct": 92.5,
            "exact_match_pct": 80.0,
            "mean_cer": 0.035,
            "mean_wer": 0.080,
            "visual_region_mean_iou": 0.820,
            "precision": 0.940,
            "recall": 0.925,
            "f1_score": 0.932,
            "page_level_accuracy_pct": 100.0,
            "missing_field_rate_pct": 7.5,
            "incorrect_association_rate_pct": 2.5
        }

        verdict_data = evaluate_acceptance_verdict(agg)
        assert verdict_data["verdict"] == "STEP7_ACCURACY_VALIDATION_PASSED"
        assert verdict_data["all_passed"] is True
        assert len(verdict_data["failed_metrics"]) == 0

    def test_dynamic_acceptance_threshold_verdict_failing(self):
        """Validates that when any mandatory threshold fails, dynamic verdict is FAILED (never hardcoded PASSED)."""
        # overall_field_accuracy below 90% and CER above 0.080
        agg = {
            "overall_field_accuracy_pct": 82.0,  # FAILS (target >= 90.0)
            "exact_match_pct": 70.0,            # FAILS (target >= 75.0)
            "mean_cer": 0.095,                  # FAILS (target <= 0.080)
            "mean_wer": 0.150,                  # FAILS (target <= 0.120)
            "visual_region_mean_iou": 0.650,    # FAILS (target >= 0.700)
            "precision": 0.850,                 # FAILS (target >= 0.900)
            "recall": 0.820,                    # FAILS (target >= 0.900)
            "f1_score": 0.835,                  # FAILS (target >= 0.900)
            "page_level_accuracy_pct": 80.0,    # FAILS (target >= 90.0)
            "missing_field_rate_pct": 18.0,     # FAILS (target <= 10.0)
            "incorrect_association_rate_pct": 5.0
        }

        verdict_data = evaluate_acceptance_verdict(agg)
        assert verdict_data["verdict"] == "STEP7_ACCURACY_VALIDATION_FAILED"
        assert verdict_data["all_passed"] is False
        assert "overall_field_accuracy_pct" in verdict_data["failed_metrics"]
        assert "mean_cer" in verdict_data["failed_metrics"]
        assert "visual_region_mean_iou" in verdict_data["failed_metrics"]
